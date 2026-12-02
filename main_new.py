import itertools, copy, os, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch import optim
from metrics import calc_multi_dice
from cmf_dataset import UnlabeledTargetDataset, CMFValidDataset
from project_config import TRAIN_DIR, VALID_DIR, SOURCE_CHECKPOINT, ADAPT_DIR, LOG_DIR
from Seg_E import SEG_E
from Seg_D import SEG_D
from train_utils import compute_dist_map

train_rate = 0.0001
num_epochs = 5
num_classes = 14
modality_nums = 14
H, W = (240, 320)
HF, WF = (H // 4, W // 4)
slice_num, slice_grouo_num = (216, 214)
teacher_ema_momentum = 0.999
GROW_START_EPOCH = 1
CONTRACT_LAYERS = 1
MAX_GROW_ITER = 5
PATH_DISTANCE_LAMBDA = 0.1
PATH_CONSENSUS_BETA = 1.0
PATH_WEIGHT_FLOOR = 0.5
BACKGROUND_TAU = 0.1
BACKGROUND_GUARD_FLOOR = 0.5
PROTO_VERIFY_TAU = 0.1
PROTO_VERIFY_FLOOR = 0.5
RANDOM_SEED = 3407
BEST_CHECKPOINT = "best_model.pth"
MODULE_EPOCH_CHECKPOINT = "module_epoch1.pth"
lambda_contrast = 0.5
contrast_temperature = 0.07
lambda_ent = 0.05
save_dir = str(ADAPT_DIR)
log_dir = str(LOG_DIR)
import logging as _logging


def _get_logger(name, fn):
    l = _logging.getLogger(name)
    l.setLevel(_logging.INFO)
    h = _logging.FileHandler(os.path.join(log_dir, fn), mode="w")
    h.setFormatter(_logging.Formatter("%(asctime)s - %(message)s"))
    for old_handler in l.handlers[:]:
        old_handler.close()
        l.removeHandler(old_handler)
    l.addHandler(h)
    return l


def _boundary(mask):
    neg = (1 - mask.float()).unsqueeze(0).unsqueeze(0)
    eroded = (
        F.max_pool2d(neg, kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
        <= 0.5
    )
    return mask & ~eroded


def contract(mask, n_layers=1):
    c = mask.clone()
    for _ in range(n_layers):
        b = _boundary(c)
        if b.sum() == 0:
            break
        c = c & ~b
    return c


@torch.no_grad()
def feature_grow(feat, seed_mask, dist_map, distance_lambda, max_iter=MAX_GROW_ITER):
    """Eight-neighbour growth with max-min paths and second-parent consensus.

    Candidate admission still follows the local cosine threshold.  Path
    reliability is the best bottleneck surplus from the contracted core to the
    candidate.  The second-best incoming parent path is retained as an
    independent same-class consensus signal.  The iteration frontier is frozen
    before evaluating the eight directions, so direction order cannot create a
    within-iteration cascade.
    """
    device = feat.device
    Hf, Wf = (feat.shape[1], feat.shape[2])
    feat_n = F.normalize(feat, dim=0)
    M = seed_mask.clone()
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    sim_maps = []
    valid_nbr = []
    for dy, dx in dirs:
        shifted = torch.roll(feat_n, shifts=(-dy, -dx), dims=(1, 2))
        sim = (feat_n * shifted).sum(dim=0)
        sim_maps.append(sim)
        v = torch.ones(Hf, Wf, dtype=torch.bool, device=device)
        if dy == -1:
            v[0, :] = False
        if dy == 1:
            v[-1, :] = False
        if dx == -1:
            v[:, 0] = False
        if dx == 1:
            v[:, -1] = False
        valid_nbr.append(v)
    arrival = torch.full((Hf, Wf), -1, dtype=torch.int16, device=device)
    arrival[seed_mask] = 0
    path_best = torch.full((Hf, Wf), float("-inf"), device=device)
    path_second = torch.full((Hf, Wf), float("-inf"), device=device)
    path_best[seed_mask] = float("inf")
    max_distance = max(np.sqrt(2.0) * max_iter, 1.0)
    dist_norm = torch.clamp(dist_map.float() / max_distance, min=0.0, max=1.0)
    total_added = 0
    n_iter = 0
    for iteration in range(max_iter):
        n_iter = iteration + 1
        b = _boundary(M)
        if b.sum() == 0:
            break
        sim_sum = torch.zeros(Hf, Wf, device=device)
        nbr_cnt = torch.zeros(Hf, Wf, device=device)
        for i_dir, (dy, dx) in enumerate(dirs):
            M_nbr = torch.roll(M.float(), shifts=(-dy, -dx), dims=(0, 1)).bool()
            M_nbr = M_nbr & valid_nbr[i_dir]
            in_M = M_nbr & b
            sim_sum += sim_maps[i_dir] * in_M.float()
            nbr_cnt += in_M.float()
        local_sim = sim_sum / torch.clamp(nbr_cnt, min=1)
        T = local_sim + float(distance_lambda) * dist_norm
        T = torch.where(b, T, torch.ones_like(T))
        candidate_masks = []
        candidate_paths = []
        M_before = M.clone()
        for i_dir, (dy, dx) in enumerate(dirs):
            M_nbr = torch.roll(M_before.float(), shifts=(-dy, -dx), dims=(0, 1)).bool()
            M_nbr = M_nbr & valid_nbr[i_dir]
            accept = ~M_nbr & b & (sim_maps[i_dir] > T)
            Q_pos = torch.roll(accept, shifts=(dy, dx), dims=(0, 1))
            if dy == -1:
                Q_pos[-1, :] = False
            if dy == 1:
                Q_pos[0, :] = False
            if dx == -1:
                Q_pos[:, -1] = False
            if dx == 1:
                Q_pos[:, 0] = False
            Q_new = Q_pos & ~M_before
            edge_surplus = torch.roll(sim_maps[i_dir] - T, shifts=(dy, dx), dims=(0, 1))
            parent_path = torch.roll(path_best, shifts=(dy, dx), dims=(0, 1))
            candidate_path = torch.minimum(parent_path, edge_surplus)
            candidate_masks.append(Q_new)
            candidate_paths.append(
                torch.where(
                    Q_new,
                    candidate_path,
                    torch.full_like(candidate_path, float("-inf")),
                )
            )
        mask_stack = torch.stack(candidate_masks, dim=0)
        union = mask_stack.any(dim=0)
        added_this = int(union.sum().item())
        if added_this == 0:
            break
        path_stack = torch.stack(candidate_paths, dim=0)
        top_paths = torch.topk(path_stack, k=2, dim=0).values
        path_best[union] = top_paths[0][union]
        path_second[union] = top_paths[1][union]
        arrival[union] = iteration + 1
        M = M_before | union
        total_added += added_this
    return (
        M,
        {
            "arrival": arrival,
            "path_best": path_best,
            "path_second": path_second,
            "n_added": total_added,
            "n_iter": n_iter,
        },
    )


def _rank01(values):
    """Within-class percentile ranks in (0, 1], without target labels."""
    if values.numel() == 0:
        return values
    order = torch.argsort(values, stable=True)
    ranks = torch.empty_like(values)
    ranks[order] = (
        torch.arange(1, values.numel() + 1, device=values.device, dtype=values.dtype)
        / values.numel()
    )
    return ranks


@torch.no_grad()
def _neighbor_context(feat_n, pseudo_ds):
    """Precompute target-local eight-neighbour feature and label context."""
    Hf, Wf = pseudo_ds.shape
    device = feat_n.device
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    sim_maps = []
    pseudo_nbr = []
    valid_nbr = []
    for dy, dx in dirs:
        shifted_feat = torch.roll(feat_n, shifts=(-dy, -dx), dims=(1, 2))
        sim_maps.append((feat_n * shifted_feat).sum(dim=0))
        pseudo_nbr.append(torch.roll(pseudo_ds, shifts=(-dy, -dx), dims=(0, 1)))
        valid = torch.ones(Hf, Wf, dtype=torch.bool, device=device)
        if dy == -1:
            valid[0, :] = False
        if dy == 1:
            valid[-1, :] = False
        if dx == -1:
            valid[:, 0] = False
        if dx == 1:
            valid[:, -1] = False
        valid_nbr.append(valid)
    return (
        dirs,
        torch.stack(sim_maps, dim=0),
        torch.stack(pseudo_nbr, dim=0),
        torch.stack(valid_nbr, dim=0),
    )


@torch.no_grad()
def _background_guard(diag, context, p_background):
    """Fuse local foreground/background competition with teacher p(background)."""
    dirs, sim_maps, pseudo_nbr, valid_nbr = context
    arrival = diag["arrival"]
    arrival_nbr = torch.stack(
        [torch.roll(arrival, shifts=(-dy, -dx), dims=(0, 1)) for dy, dx in dirs], dim=0
    )
    earlier_same_class = (
        valid_nbr & (arrival_nbr >= 0) & (arrival_nbr < arrival.unsqueeze(0))
    )
    local_background = valid_nbr & (pseudo_nbr == 0)
    neg_inf = torch.full_like(sim_maps, float("-inf"))
    s_fg = torch.where(earlier_same_class, sim_maps, neg_inf).max(dim=0).values
    s_bg = torch.where(local_background, sim_maps, neg_inf).max(dim=0).values
    has_fg = earlier_same_class.any(dim=0)
    has_bg = local_background.any(dim=0)
    s_fg = torch.where(has_fg, s_fg, torch.full_like(s_fg, -1.0))
    s_bg = torch.where(has_bg, s_bg, torch.full_like(s_bg, -1.0))
    background_risk = torch.sigmoid((s_bg - s_fg) / BACKGROUND_TAU)
    background_risk = torch.where(
        has_bg, background_risk, torch.zeros_like(background_risk)
    )
    guard = 1.0 - p_background.clamp(0.0, 1.0) * background_risk
    return (guard.clamp(0.0, 1.0), has_fg, has_bg)


class ProtoBank:
    def __init__(self, ncls, dim=256, m=0.999, device="cuda"):
        self.p = torch.zeros(ncls, dim, device=device)
        self.acc = torch.zeros(ncls, dim, device=device)
        self.cnt = torch.zeros(ncls, device=device)
        self.ok = torch.zeros(ncls, dtype=torch.bool, device=device)
        self.m = m

    @torch.no_grad()
    def upd(self, feats, cid):
        if feats.shape[0] == 0:
            return
        new = feats.mean(dim=0)
        if not self.ok[cid]:
            self.acc[cid] += new * feats.shape[0]
            self.cnt[cid] += feats.shape[0]
            if self.cnt[cid] >= 30:
                self.p[cid] = F.normalize(self.acc[cid] / self.cnt[cid], dim=0)
                self.ok[cid] = True
        else:
            self.p[cid] = F.normalize(self.m * self.p[cid] + (1 - self.m) * new, dim=0)

    def get(self, cid):
        return self.p[cid]

    def get_all(self):
        return self.p

    def ready(self, cid):
        return self.ok[cid].item()

    def grow_ready(self, skip_set=None):
        if skip_set is None:
            skip_set = set()
        for cid in range(1, num_classes):
            if cid in skip_set:
                continue
            if not self.ok[cid]:
                return False
        return True

    def get_skip_classes(self):
        return {cid for cid in range(1, num_classes) if not self.ok[cid]}


@torch.no_grad()
def collect_proto_slice(feat_up, pseudo_ds, proto_bank):
    bg_mask = pseudo_ds == 0
    if bg_mask.sum() > 20:
        bg_idx = torch.where(bg_mask.reshape(-1))[0]
        if len(bg_idx) > 500:
            bg_idx = bg_idx[torch.randperm(len(bg_idx))[:500]]
        proto_bank.upd(feat_up.reshape(256, -1)[:, bg_idx].T, 0)
    for cid in range(1, num_classes):
        mask_c = pseudo_ds == cid
        n_px = mask_c.sum().item()
        if n_px == 0:
            continue
        if n_px <= 2:
            seed = mask_c
        else:
            seed = contract(mask_c, CONTRACT_LAYERS)
            if seed.sum() < 2:
                seed = mask_c
        proto_bank.upd(feat_up[:, seed].T, cid)


@torch.no_grad()
def grow_slice(feat_up, pseudo_ds, teacher_prob_slice, proto_bank, skip_classes):
    """Create risk-conditioned path proposals with teacher-aware verification.

    Classes first grow independently.  Path reliability and same-class parent
    consensus propose spatially continuous candidates. Background candidates
    are handled by the dedicated background guard. Candidates that invade a
    different foreground pseudo-label are verified by the global prototypes
    and by the teacher's class uncertainty. Multi-class claims use stable
    global-prototype semantic scores.
    """
    feat_n = F.normalize(feat_up, dim=0)
    context = _neighbor_context(feat_n, pseudo_ds)
    ready_proto_classes = [
        c
        for c in range(num_classes)
        if proto_bank.ready(c) and (c == 0 or c not in skip_classes)
    ]
    ready_proto_matrix = F.normalize(
        torch.stack([proto_bank.get(c) for c in ready_proto_classes], dim=0), dim=1
    )
    proto_col = {cid: idx for idx, cid in enumerate(ready_proto_classes)}
    raw_claims = {}
    for cid in range(1, num_classes):
        if cid in skip_classes:
            continue
        if not proto_bank.ready(cid):
            continue
        mask_c = pseudo_ds == cid
        n_px = mask_c.sum().item()
        if n_px == 0:
            continue
        if n_px <= 2:
            seed = mask_c
        else:
            seed = contract(mask_c, CONTRACT_LAYERS)
            if seed.sum() < 2:
                seed = mask_c
        if seed.sum() < 2:
            continue
        seed_np = seed.cpu().numpy()
        dist_np = compute_dist_map(seed_np)
        dist_map = torch.from_numpy(dist_np).to(feat_up.device)
        effective_distance_lambda = PATH_DISTANCE_LAMBDA
        grown, stats = feature_grow(
            feat_up, seed, dist_map, effective_distance_lambda, MAX_GROW_ITER
        )
        new_px = grown & ~mask_c
        if new_px.sum() > 0:
            path_best = stats["path_best"][new_px]
            path_second = stats["path_second"][new_px]
            second_valid = torch.isfinite(path_second)
            second_ratio = torch.zeros_like(path_best)
            denominator = torch.clamp(
                torch.abs(path_best), min=torch.finfo(path_best.dtype).eps
            )
            second_ratio[second_valid] = torch.clamp(
                path_second[second_valid] / denominator[second_valid], min=0.0, max=1.0
            )
            path_rank = _rank01(path_best)
            path_rank = PATH_WEIGHT_FLOOR + (1.0 - PATH_WEIGHT_FLOOR) * path_rank
            path_weight_values = path_rank * (1.0 + PATH_CONSENSUS_BETA * second_ratio)
            path_weight = torch.zeros(
                pseudo_ds.shape, dtype=path_best.dtype, device=path_best.device
            )
            path_weight[new_px] = path_weight_values
            observed_guard, _, _ = _background_guard(
                stats, context, teacher_prob_slice[0]
            )
            applied_guard = (
                BACKGROUND_GUARD_FLOOR + (1.0 - BACKGROUND_GUARD_FLOOR) * observed_guard
            )
            candidate_feat = feat_n[:, new_px].T
            global_scores = torch.mm(candidate_feat, ready_proto_matrix.T)
            target_col = proto_col[cid]
            global_target_score = global_scores[:, target_col]
            global_alternatives = global_scores.clone()
            global_alternatives[:, target_col] = float("-inf")
            target_score = global_target_score
            strongest_alternative = global_alternatives.max(dim=1).values
            proto_margin_values = target_score - strongest_alternative
            proto_confidence_values = torch.sigmoid(
                proto_margin_values / PROTO_VERIFY_TAU
            )
            original_labels = pseudo_ds[new_px]
            cross_foreground = (original_labels > 0) & (original_labels != cid)
            candidate_teacher_prob = teacher_prob_slice[:, new_px].T
            original_teacher_prob = candidate_teacher_prob.gather(
                1, original_labels.unsqueeze(1)
            ).squeeze(1)
            target_teacher_prob = candidate_teacher_prob[:, cid]
            teacher_ambiguity = 1.0 - torch.clamp(
                original_teacher_prob - target_teacher_prob, min=0.0, max=1.0
            )
            proto_gate_values = torch.ones_like(proto_confidence_values)
            proto_gate_values[cross_foreground] = (
                PROTO_VERIFY_FLOOR
                + (1.0 - PROTO_VERIFY_FLOOR) * proto_confidence_values[cross_foreground]
            ) * teacher_ambiguity[cross_foreground]
            proto_gate = torch.ones(
                pseudo_ds.shape, dtype=feat_up.dtype, device=feat_up.device
            )
            proto_gate[new_px] = proto_gate_values
            semantic_score = torch.full(
                pseudo_ds.shape,
                float("-inf"),
                dtype=feat_up.dtype,
                device=feat_up.device,
            )
            semantic_score[new_px] = target_score
            raw_claims[cid] = {
                "mask": new_px,
                "path_weight": path_weight,
                "applied_background_guard": applied_guard,
                "prototype_gate": proto_gate,
                "semantic_score": semantic_score,
            }
    if not raw_claims:
        return {}
    claim_classes = list(raw_claims.keys())
    claim_stack = torch.stack([raw_claims[cid]["mask"] for cid in claim_classes], dim=0)
    claim_count = claim_stack.sum(dim=0)
    conflict_mask = claim_count > 1
    resolved_masks = {
        cid: raw_claims[cid]["mask"] & (claim_count == 1) for cid in claim_classes
    }
    if conflict_mask.any():
        valid_claims = claim_stack[:, conflict_mask].T
        proto_scores = torch.stack(
            [raw_claims[cid]["semantic_score"] for cid in claim_classes], dim=0
        )[:, conflict_mask].T
        proto_scores = proto_scores.masked_fill(~valid_claims, float("-inf"))
        proto_winner_idx = proto_scores.argmax(dim=1)
        winner_idx = proto_winner_idx
        conflict_rows, conflict_cols = torch.where(conflict_mask)
        if winner_idx is not None:
            for k, cid in enumerate(claim_classes):
                won = winner_idx == k
                if won.any():
                    winner_mask = torch.zeros_like(conflict_mask)
                    winner_mask[conflict_rows[won], conflict_cols[won]] = True
                    resolved_masks[cid] = resolved_masks[cid] | winner_mask
    grown_targets = {}
    for cid in claim_classes:
        won_mask = resolved_masks[cid]
        if won_mask.any():
            path_weight = raw_claims[cid]["path_weight"]
            applied_guard = raw_claims[cid]["applied_background_guard"]
            prototype_gate = raw_claims[cid]["prototype_gate"]
            final_weight = torch.zeros_like(path_weight)
            final_weight[won_mask] = (
                path_weight[won_mask]
                * applied_guard[won_mask]
                * prototype_gate[won_mask]
            )
            grown_targets[cid] = {"mask": won_mask, "weight": final_weight}
    return grown_targets


@torch.no_grad()
def validate_models(SE, SD, loader, device, tag=""):
    SE.eval()
    SD.eval()
    all_d = []
    for T_batch in tqdm(loader, total=len(loader), desc=f"[Valid {tag}]", leave=False):
        img = T_batch["ct"].to(device)
        lbl = T_batch["ct_seg"].to(device)
        pred = torch.zeros(1, modality_nums, slice_num, H, W).to(device)
        cnt = torch.zeros(1, slice_num).to(device)
        for si in range(slice_grouo_num):
            s, e = (si, si + 3)
            out = SD(SE(img[:, s:e]))
            pred[:, :, s:e] += out
            cnt[:, s:e] += 1
        for j in range(slice_num):
            pred[0, :, j] /= cnt[0, j]
        rs = torch.argmax(pred, dim=1)
        all_d.append(calc_multi_dice(rs[0], lbl[0], num_classes))
    arr = np.array(all_d)
    pc = arr.mean(axis=0)
    return (pc.mean(), pc)


@torch.no_grad()
def update_teacher(tm, sm, momentum):
    for tp, sp in zip(tm.parameters(), sm.parameters()):
        tp.data = momentum * tp.data + (1 - momentum) * sp.data


def downsample_teacher_probabilities(probabilities):
    """Resize [B, class, three_slices, H, W] to [B, slice, class, HF, WF]."""
    batch_size, n_classes, n_slices = probabilities.shape[:3]
    flat = probabilities.permute(0, 2, 1, 3, 4).reshape(
        batch_size * n_slices,
        n_classes,
        probabilities.shape[-2],
        probabilities.shape[-1],
    )
    flat = F.interpolate(flat, size=(HF, WF), mode="bilinear", align_corners=False)
    return flat.reshape(batch_size, n_slices, n_classes, HF, WF)


def teacher_probabilities(decoder_output):
    """Match the current SEG_D eval contract without costly GPU reductions.

    SEG_D already applies softmax in eval mode only when its batch size is one;
    larger teacher batches still return logits.
    """
    if decoder_output.shape[0] == 1:
        return decoder_output
    return F.softmax(decoder_output, dim=1)


def set_reproducible_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def main():
    global tlog, vlog
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    tlog = _get_logger("train", "train.log")
    vlog = _get_logger("valid", "valid.log")
    set_reproducible_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_generator = torch.Generator()
    train_generator.manual_seed(RANDOM_SEED)
    train_ldr = DataLoader(
        UnlabeledTargetDataset(
            data_root=TRAIN_DIR, modality="ct", n_slices=3, joint_transform=None
        ),
        batch_size=4,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
    )
    valid_ldr = DataLoader(
        CMFValidDataset(data_root=VALID_DIR, modality="ct"),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    def collect_protos(TE, TD, proto_bank):
        proto_bank.__init__(num_classes, 256, 0.999, device)
        TE.eval()
        TD.eval()
        for T_batch in tqdm(
            train_ldr, total=len(train_ldr), desc="[ProtoCollect]", leave=False
        ):
            images = T_batch["ct"].to(device)
            with torch.no_grad():
                t_feat = TE(images)
                t_feat_up = F.interpolate(
                    t_feat, size=(HF, WF), mode="bilinear", align_corners=False
                )
                t_out = TD(t_feat)
                t_prob = teacher_probabilities(t_out)
                _, pseudo = t_prob.max(dim=1)
            pseudo_ds = F.interpolate(
                pseudo.float(), size=(HF, WF), mode="nearest"
            ).long()
            for b in range(t_feat_up.shape[0]):
                for s in range(3):
                    collect_proto_slice(t_feat_up[b], pseudo_ds[b, s], proto_bank)

    SE = SEG_E(3, 32).to(device)
    SD = SEG_D(256, 256).to(device)
    ck = torch.load(SOURCE_CHECKPOINT, map_location=device)
    SE.load_state_dict(ck["encoder"])
    SD.load_state_dict(ck["decoder"])
    print("Source model loaded.")
    print(
        f"PCRC-SFDA | lambda_d={PATH_DISTANCE_LAMBDA:g} | beta={PATH_CONSENSUS_BETA:g} | seed={RANDOM_SEED}"
    )
    TE = copy.deepcopy(SE)
    TD = copy.deepcopy(SD)
    for p in itertools.chain(TE.parameters(), TD.parameters()):
        p.requires_grad = False
    proto_bank = ProtoBank(num_classes, 256, 0.999, device=device)
    opt = optim.Adam(itertools.chain(SE.parameters(), SD.parameters()), lr=train_rate)
    base_dice, _ = validate_models(SE, SD, valid_ldr, device, "Baseline")
    print(f"Baseline DSC: {base_dice:.4f}")
    best_dice = 0.0
    SE.train()
    SD.train()
    TE.eval()
    TD.eval()
    ep_l, ep_ce, ep_ent, n_b = (0, 0, 0, 0)
    pbar = tqdm(train_ldr, total=len(train_ldr), desc=f"[Train-0/{num_epochs - 1}]")
    for T_batch in pbar:
        images = T_batch["ct"].to(device)
        TE.eval()
        TD.eval()
        with torch.no_grad():
            t_out = TD(TE(images))
            t_prob = teacher_probabilities(t_out)
            _, pseudo = t_prob.max(dim=1)
        outputs = SD(SE(images))
        loss_ce = F.cross_entropy(outputs, pseudo)
        probs = F.softmax(outputs, dim=1)
        loss_entropy = -(probs * torch.log(probs + 1e-08)).sum(dim=1).mean()
        loss = loss_ce + lambda_ent * loss_entropy
        opt.zero_grad()
        loss.backward()
        opt.step()
        update_teacher(TE, SE, teacher_ema_momentum)
        update_teacher(TD, SD, teacher_ema_momentum)
        ep_l += loss.item()
        ep_ce += loss_ce.item()
        ep_ent += loss_entropy.item()
        n_b += 1
        pbar.set_postfix_str(f"L={loss.item():.3f} [CE+Entropy warmup]")
    nb = max(n_b, 1)
    print(
        f"\nEpoch 0/{num_epochs - 1} | L={ep_l / nb:.4f} ce={ep_ce / nb:.4f} ent={ep_ent / nb:.4f} [CE+Entropy warmup]"
    )
    tlog.info(
        f"Epoch 0/{num_epochs - 1} | L={ep_l / nb:.4f} ce={ep_ce / nb:.4f} ent={ep_ent / nb:.4f} [CE+Entropy warmup]"
    )
    md, pc = validate_models(SE, SD, valid_ldr, device, "Epoch 0")
    print(f"  DSC={md:.4f} (vs {base_dice:.4f}: {md - base_dice:+.4f})")
    cs = " | ".join([f"C{c + 1}:{pc[c]:.4f}" for c in range(13)])
    vlog.info(f"Epoch 0 | DSC={md:.4f} | {cs}")
    if md > best_dice:
        best_dice = md
        torch.save(
            {"encoder": SE.state_dict(), "decoder": SD.state_dict()},
            os.path.join(save_dir, BEST_CHECKPOINT),
        )
        print(f"  >>> Best! DSC={md:.5f}")
    print("\n>>> Collecting initial prototypes...")
    collect_protos(TE, TD, proto_bank)
    skip_classes = proto_bank.get_skip_classes()
    grow_ok = proto_bank.grow_ready(skip_classes)
    print(f"   Proto ready: {grow_ok}, skip: {skip_classes}")
    for epoch in range(1, num_epochs):
        SE.train()
        SD.train()
        TE.eval()
        TD.eval()
        ep_l, ep_ce, ep_ent, ep_con, n_b = (0, 0, 0, 0, 0)
        ep_con_batches = 0
        ep_grown_pixels = 0
        ep_final_weight = 0.0
        grow_enabled = epoch >= GROW_START_EPOCH and grow_ok
        pbar = tqdm(
            train_ldr, total=len(train_ldr), desc=f"[Train-{epoch}/{num_epochs - 1}]"
        )
        for T_batch in pbar:
            images = T_batch["ct"].to(device)
            TE.eval()
            TD.eval()
            with torch.no_grad():
                t_feat = TE(images)
                t_out = TD(t_feat)
                t_prob = teacher_probabilities(t_out)
                _, pseudo_init = t_prob.max(dim=1)
                if grow_enabled:
                    t_feat_up = F.interpolate(
                        t_feat, size=(HF, WF), mode="bilinear", align_corners=False
                    )
            if grow_enabled:
                pseudo_ds = F.interpolate(
                    pseudo_init.float(), size=(HF, WF), mode="nearest"
                ).long()
                t_prob_ds = downsample_teacher_probabilities(t_prob)
            all_grown_targets = []
            if grow_enabled:
                for b in range(t_feat_up.shape[0]):
                    for s in range(3):
                        targets = grow_slice(
                            t_feat_up[b],
                            pseudo_ds[b, s],
                            t_prob_ds[b, s],
                            proto_bank,
                            skip_classes,
                        )
                        all_grown_targets.append(targets)
            refined = pseudo_init
            s_feat = SE(images)
            outputs = SD(s_feat)
            loss_ce = F.cross_entropy(outputs, refined)
            student_prob = F.softmax(outputs, dim=1)
            loss_entropy = (
                -(student_prob * torch.log(student_prob + 1e-08)).sum(dim=1).mean()
            )
            loss = loss_ce + lambda_ent * loss_entropy
            batch_contrast = None
            batch_grown_pixels = 0
            batch_final_weight = 0.0
            if grow_enabled and all_grown_targets:
                s_feat_up = F.interpolate(
                    s_feat, size=(HF, WF), mode="bilinear", align_corners=False
                )
                s_feat_up_n = F.normalize(s_feat_up, dim=1)
                contrast_numerator = torch.tensor(0.0, device=device)
                contrast_weight_sum = torch.tensor(0.0, device=device)
                proto_all = proto_bank.get_all()
                ready_fg = [
                    c
                    for c in range(1, num_classes)
                    if proto_bank.ready(c) and c not in skip_classes
                ]
                if ready_fg:
                    proto_all_n = F.normalize(proto_all, dim=1)
                    proto_bg = proto_all_n[0:1] if proto_bank.ready(0) else None
                    for idx_in_batch, targets in enumerate(all_grown_targets):
                        b_idx = idx_in_batch // 3
                        s_feat_up_s = s_feat_up_n[b_idx]
                        for cid, target in targets.items():
                            if cid not in ready_fg:
                                continue
                            new_mask = target["mask"]
                            f_px = s_feat_up_s[:, new_mask].T
                            if f_px.shape[0] == 0:
                                continue
                            f_px = F.normalize(f_px, dim=1)
                            pc = proto_all_n[cid : cid + 1]
                            pos_sim = (f_px * pc).sum(dim=1, keepdim=True)
                            other_fg = [c for c in ready_fg if c != cid]
                            neg_list = [proto_bg] if proto_bg is not None else []
                            if other_fg:
                                neg_list.append(proto_all_n[other_fg])
                            if not neg_list:
                                continue
                            neg_protos = torch.cat(neg_list, dim=0)
                            logits = (
                                torch.cat(
                                    [pos_sim, torch.mm(f_px, neg_protos.T)], dim=1
                                )
                                / contrast_temperature
                            )
                            per_pixel_loss = F.cross_entropy(
                                logits,
                                torch.zeros(
                                    f_px.shape[0], dtype=torch.long, device=device
                                ),
                                reduction="none",
                            )
                            pixel_weights = target["weight"][new_mask]
                            region_weight_sum = pixel_weights.sum()
                            region_loss_numerator = (
                                pixel_weights * per_pixel_loss
                            ).sum()
                            contrast_numerator += region_loss_numerator
                            contrast_weight_sum += region_weight_sum
                            batch_grown_pixels += int(new_mask.sum().item())
                    if contrast_weight_sum.item() > 0:
                        batch_contrast = contrast_numerator / (
                            contrast_weight_sum + 1e-08
                        )
                        loss = loss + lambda_contrast * batch_contrast
                        batch_final_weight = float(contrast_weight_sum.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            update_teacher(TE, SE, teacher_ema_momentum)
            update_teacher(TD, SD, teacher_ema_momentum)
            ep_l += loss.item()
            ep_ce += loss_ce.item()
            ep_ent += loss_entropy.item()
            n_b += 1
            ep_grown_pixels += batch_grown_pixels
            ep_final_weight += batch_final_weight
            if batch_contrast is not None:
                ep_con += batch_contrast.item()
                ep_con_batches += 1
            contrast_value = 0.0 if batch_contrast is None else batch_contrast.item()
            pbar.set_postfix_str(
                f"L={loss.item():.3f} con={contrast_value:.3f} px={batch_grown_pixels} grow={grow_enabled}"
            )
        nb = max(n_b, 1)
        mean_con = ep_con / max(ep_con_batches, 1)
        mean_weight = ep_final_weight / max(ep_grown_pixels, 1)
        print(
            f"\nEpoch {epoch}/{num_epochs - 1} | L={ep_l / nb:.4f} ce={ep_ce / nb:.4f} ent={ep_ent / nb:.4f} con={mean_con:.4f} px={ep_grown_pixels} w={mean_weight:.4f} grow={grow_enabled} skip={skip_classes}"
        )
        tlog.info(
            f"Epoch {epoch}/{num_epochs - 1} | L={ep_l / nb:.4f} ce={ep_ce / nb:.4f} ent={ep_ent / nb:.4f} con={mean_con:.4f} px={ep_grown_pixels} w={mean_weight:.4f} grow={grow_enabled} skip={skip_classes}"
        )
        md, pc = validate_models(
            SE, SD, valid_ldr, device, f"Epoch {epoch}/{num_epochs - 1}"
        )
        print(f"  DSC={md:.4f} (vs {base_dice:.4f}: {md - base_dice:+.4f})")
        cs = " | ".join([f"C{c + 1}:{pc[c]:.4f}" for c in range(13)])
        vlog.info(f"Epoch {epoch}/{num_epochs - 1} | DSC={md:.4f} | {cs}")
        tlog.info(
            f"EPOCH {epoch} | DSC={md:.4f} | ce={ep_ce / nb:.4f} | ent={ep_ent / nb:.4f} | con={mean_con:.4f} | px={ep_grown_pixels} | w={mean_weight:.4f} | grow={grow_enabled} | skip={skip_classes} | {cs}"
        )
        if epoch == GROW_START_EPOCH:
            torch.save(
                {"encoder": SE.state_dict(), "decoder": SD.state_dict()},
                os.path.join(save_dir, MODULE_EPOCH_CHECKPOINT),
            )
        if md > best_dice:
            best_dice = md
            torch.save(
                {"encoder": SE.state_dict(), "decoder": SD.state_dict()},
                os.path.join(save_dir, BEST_CHECKPOINT),
            )
            print(f"  >>> New best! DSC={md:.5f}")
        else:
            print(f"  DSC={md:.5f} (best={best_dice:.5f})")
    print(
        f"\nBaseline={base_dice:.4f} Best={best_dice:.4f} Gain={best_dice - base_dice:+.4f}"
    )


if __name__ == "__main__":
    main()
