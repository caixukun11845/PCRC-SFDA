import itertools
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch import nn, optim
from metrics import calc_multi_dice
from cmf_dataset import CMFTrainDataset, CMFValidDataset
from Seg_E import SEG_E
from Seg_D import SEG_D
from dataset import CMFRandomGenerator
from project_config import TRAIN_DIR, VALID_DIR, PARAM_DIR, SOURCE_CHECKPOINT

train_rate = 0.0001
num_epochs = 50
num_classes = 14
modality_nums = 14
H = 240
W = 320
slice_num = 216
slice_grouo_num = 214
ema_momentum = 0.999


def main():
    PARAM_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    train_transform = CMFRandomGenerator(SpatialAug=True, IntensityAug=True)
    train_dataloader_S = DataLoader(
        CMFTrainDataset(
            data_root=TRAIN_DIR,
            modality="mr",
            n_slices=3,
            joint_transform=train_transform,
        ),
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )
    valid_dataloader_T = DataLoader(
        CMFValidDataset(data_root=VALID_DIR, modality="ct"),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    valid_dataloader_S = DataLoader(
        CMFValidDataset(data_root=TRAIN_DIR, modality="mr"),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Seg_Encoder = SEG_E(in_channel=3, out_channel=32).to(device)
    Seg_Decoder = SEG_D(in_channel=256, out_channel=256).to(device)
    optimizer = optim.Adam(
        itertools.chain(Seg_Encoder.parameters(), Seg_Decoder.parameters()),
        lr=train_rate,
    )
    criterion = nn.CrossEntropyLoss().to(device)
    best_results = {"ct_DSC": 0.0, "mri_DSC": 0.0}
    prototypes = torch.zeros(num_classes, num_classes).to(device)
    prototype_initialized = torch.zeros(num_classes, dtype=torch.bool).to(device)
    for epoch in range(num_epochs):
        Seg_Encoder.train()
        Seg_Decoder.train()
        train_tqdm = tqdm(train_dataloader_S, total=len(train_dataloader_S))
        train_tqdm.set_description("[Train-%d/%d]" % (epoch, num_epochs))
        for i, mri_batch in enumerate(train_tqdm):
            images = mri_batch["mr"].to(device)
            labels = mri_batch["mr_seg"].to(device)
            outputs = Seg_Decoder(Seg_Encoder(images))
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                probs = F.softmax(outputs, dim=1)
                for c in range(num_classes):
                    mask = labels == c
                    pixel_count = mask.sum().float()
                    if pixel_count > 0:
                        mask_exp = mask.unsqueeze(1).expand_as(probs)
                        class_proto = (probs * mask_exp.float()).sum(
                            dim=(0, 2, 3, 4)
                        ) / pixel_count
                        if not prototype_initialized[c]:
                            prototypes[c] = class_proto
                            prototype_initialized[c] = True
                        else:
                            prototypes[c] = (
                                ema_momentum * prototypes[c]
                                + (1 - ema_momentum) * class_proto
                            )
            train_tqdm.set_postfix_str(f"Loss: {loss.item()}")
        initialized_count = prototype_initialized.sum().item()
        print(
            f"Epoch {epoch}: {initialized_count}/{num_classes} class prototypes initialized"
        )
        ct_DSC_list = []
        mri_DSC_list = []
        Seg_Encoder.eval()
        Seg_Decoder.eval()
        train_tqdm = tqdm(
            zip(valid_dataloader_T, valid_dataloader_S), total=len(valid_dataloader_T)
        )
        train_tqdm.set_description("[Valid-%d/%d]" % (epoch, num_epochs))
        for i, (ct_batch, mri_batch) in enumerate(train_tqdm):
            image_ct = ct_batch["ct"].to(device)
            image_mri = mri_batch["mr"].to(device)
            label_ct = ct_batch["ct_seg"].to(device)
            label_mri = mri_batch["mr_seg"].to(device)
            ct_seg_pred = torch.zeros(1, modality_nums, slice_num, H, W).to(device)
            mri_seg_pred = torch.zeros(1, modality_nums, slice_num, H, W).to(device)
            counts = torch.zeros(1, slice_num).to(device)
            for slice_index in range(slice_grouo_num):
                start_index = slice_index
                end_index = start_index + 3
                image_ct_ = image_ct[:, start_index:end_index]
                image_mri_ = image_mri[:, start_index:end_index]
                with torch.no_grad():
                    S_CT = Seg_Decoder(Seg_Encoder(image_ct_))
                    S_MRI = Seg_Decoder(Seg_Encoder(image_mri_))
                    ct_seg_pred[:, :, start_index:end_index] += S_CT
                    mri_seg_pred[:, :, start_index:end_index] += S_MRI
                    counts[:, start_index:end_index] += 1
            for j in range(slice_num):
                ct_seg_pred[0, :, j] /= counts[0, j]
                mri_seg_pred[0, :, j] /= counts[0, j]
            real_ct_seg = torch.argmax(ct_seg_pred, dim=1)
            real_mri_seg = torch.argmax(mri_seg_pred, dim=1)
            ct_DSC = calc_multi_dice(real_ct_seg[0], label_ct[0], 14)
            ct_DSC_mean = torch.tensor(ct_DSC).mean()
            ct_DSC_list.append(ct_DSC_mean)
            mri_DSC = calc_multi_dice(real_mri_seg[0], label_mri[0], 14)
            mri_DSC_mean = torch.tensor(mri_DSC).mean()
            mri_DSC_list.append(mri_DSC_mean)
        mri_DSC_total_mean = torch.tensor(mri_DSC_list).mean()
        ct_DSC_total_mean = torch.tensor(ct_DSC_list).mean()
        print(
            f"CT_DSC_total_mean : {ct_DSC_total_mean},MRI_DSC_total_mean : {mri_DSC_total_mean}"
        )
        if mri_DSC_total_mean > best_results["mri_DSC"]:
            best_results = {
                "ct_DSC": ct_DSC_total_mean.item(),
                "mri_DSC": mri_DSC_total_mean.item(),
            }
            save_dir = str(PARAM_DIR)
            torch.save(
                {
                    "encoder": Seg_Encoder.state_dict(),
                    "decoder": Seg_Decoder.state_dict(),
                    "prototypes": prototypes.cpu(),
                    "prototype_initialized": prototype_initialized.cpu(),
                },
                SOURCE_CHECKPOINT,
            )
            print(
                "\nSave my models with the max mri_DSC of source image(%.5f)!"
                % mri_DSC_total_mean
            )
    save_dir = str(PARAM_DIR)
    torch.save(
        {
            "prototypes": prototypes.cpu(),
            "prototype_initialized": prototype_initialized.cpu(),
        },
        os.path.join(save_dir, "source_prototypes.pth"),
    )
    print("\nSource domain class prototypes saved!")
    print(f"Prototype shape: {prototypes.shape}")
    for c in range(num_classes):
        if prototype_initialized[c]:
            print(
                f"  Class {c}: max_prob={prototypes[c].max().item():.4f}, argmax={prototypes[c].argmax().item()}"
            )


if __name__ == "__main__":
    main()
