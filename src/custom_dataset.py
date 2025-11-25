import os
from PIL import Image
from torchvision.datasets.vision import VisionDataset
from torchvision.datasets.folder import default_loader, has_file_allowed_extension

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')

def find_classes(directory):
    """Finds the class folders in a dataset."""
    classes = [d.name for d in os.scandir(directory) if d.is_dir()]
    classes.sort()
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    return classes, class_to_idx

def make_dataset(directory, class_to_idx, extensions):
    """Creates a list of (sample path, class_index) tuples."""
    dataset = []
    directory = os.path.expanduser(directory)

    for target_class in sorted(class_to_idx.keys()):
        class_index = class_to_idx[target_class]
        target_dir = os.path.join(directory, target_class)

        if not os.path.isdir(target_dir):
            continue

        for root, _, fnames in sorted(os.walk(target_dir)):
            for fname in sorted(fnames):
                if has_file_allowed_extension(fname, extensions):
                    path = os.path.join(root, fname)
                    item = (path, class_index)
                    dataset.append(item)

    return dataset

class ImageFolderClean(VisionDataset):
    def __init__(self, root, transform=None, target_transform=None,
                 loader=default_loader, extensions=IMG_EXTENSIONS):
        super().__init__(root, transform=transform, target_transform=target_transform)
        classes, class_to_idx = find_classes(self.root)
        samples = make_dataset(self.root, class_to_idx, extensions)

        if len(samples) == 0:
            raise RuntimeError(f"Found 0 files in {self.root}. Supported extensions: {', '.join(extensions)}")

        self.loader = loader
        self.extensions = extensions
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.samples = samples
        self.targets = [s[1] for s in samples]

    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)

        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return sample, target

    def __len__(self):
        return len(self.samples)