"""HDF5 datasets for source supervision, raw target adaptation and evaluation."""

import os
import h5py
import numpy as np
from torch.utils.data import Dataset


class UnlabeledTargetDataset(Dataset):
    """Target adaptation reads image datasets only, never ground truth."""

    def __init__(self, data_root, modality="ct", n_slices=3, joint_transform=None):
        if joint_transform is not None:
            raise ValueError(
                "Target adaptation requires raw images without augmentation."
            )
        self.modality = modality.lower()
        self.n_slices = n_slices
        self.data_file = h5py.File(
            os.path.join(data_root, f"unpaired_{self.modality}.h5"), "r"
        )
        self.images = self.data_file[self.modality]
        self.slice_nums = self.images.shape[1] - n_slices + 1
        self.length = self.images.shape[0] * self.slice_nums

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        patient, start = divmod(index, self.slice_nums)
        image = np.asarray(self.images[patient, start : start + self.n_slices])
        return {self.modality: image}


class CMFTrainDataset(Dataset):
    def __init__(
        self,
        data_root,
        modality,
        n_slices=3,
        image_transform=None,
        joint_transform=None,
    ):
        self.modality = (
            modality.lower()
        )  # ct图像或mri图像,将模态转换为小写字母，确保输入一致性。
        assert self.modality in (
            "ct",
            "mr",
        )  # 使用 assert 语句确保模态只能是 'ct' 或 'mri'
        self.n_slices = n_slices  # 一次要取的切片数量
        self.image_transform = image_transform
        self.joint_transform = joint_transform  # 同时对image和label做数据增强

        self.data_file = h5py.File(
            os.path.join(data_root, "unpaired_%s.h5" % self.modality), "r"
        )  # 输入文件路径，读取数据
        self.image_nums = self.data_file[self.modality].shape[0]  # 病人数量
        self.slice_nums = (
            self.data_file[self.modality].shape[1] - n_slices + 1
        )  # 每个病人的切片数量
        self.length = (
            self.image_nums * self.slice_nums
        )  # 训练集长度(病人数量*每个病人的切片数量)

    def __getitem__(self, index):
        image_index = index // self.slice_nums  # 第几个病人
        slice_index = index % self.slice_nums  # 第几份切片

        image = self.data_file[self.modality][
            image_index, slice_index : slice_index + self.n_slices
        ]
        if self.image_transform is not None:
            image = self.image_transform(image)

        # 读取标签
        label = None
        ct_label_name = "ct_seg"
        if ct_label_name in self.data_file:
            label = self.data_file[ct_label_name][
                image_index, slice_index : slice_index + self.n_slices
            ]
        mri_label_name = "mr_seg"
        if mri_label_name in self.data_file:
            label = self.data_file[mri_label_name][
                image_index, slice_index : slice_index + self.n_slices
            ]

        # 联合数据增强（同时对image和label做相同的空间变换）
        if self.joint_transform is not None and label is not None:
            image, label = self.joint_transform(image.astype(np.float32), label)

        data_item = {self.modality: image}
        if ct_label_name in self.data_file:
            data_item[ct_label_name] = label.astype(np.int64)
        if mri_label_name in self.data_file:
            data_item[mri_label_name] = label.astype(np.int64)

        return data_item

    def __len__(self):
        return self.length


class CMFValidDataset(Dataset):
    def __init__(self, data_root, modality, n_slices=3, image_transform=None):
        self.modality = (
            modality.lower()
        )  # ct图像或mri图像,将模态转换为小写字母，确保输入一致性。
        assert self.modality in (
            "ct",
            "mr",
        )  # 使用 assert 语句确保模态只能是 'ct' 或 'mri'
        self.image_transform = image_transform

        self.data_file = h5py.File(
            os.path.join(data_root, "unpaired_%s.h5" % self.modality), "r"
        )  # 输入文件路径，读取数据
        self.image_nums = self.data_file[self.modality].shape[0]  # 病人数量
        self.slice_nums = self.data_file[self.modality].shape[1]  # 每个病人的切片数量
        self.length = self.image_nums  # 训练集长度(病人数量)

    def __getitem__(self, index):
        image = self.data_file[self.modality][index]
        if self.image_transform is not None:
            image = self.image_transform(image)
        data_item = {self.modality: image}

        ct_label_name = "ct_seg"
        if ct_label_name in self.data_file:
            label = self.data_file[ct_label_name][index]
            data_item[ct_label_name] = label.astype(np.int64)

        mri_label_name = "mr_seg"
        if mri_label_name in self.data_file:
            label = self.data_file[mri_label_name][index]
            data_item[mri_label_name] = label.astype(np.int64)

        return data_item

    def __len__(self):
        return self.length
