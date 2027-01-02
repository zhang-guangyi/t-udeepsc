from data import CIFAR_CR, SST_CR
from timm.data import create_transform
from torchvision import transforms
from vqa_utils import VQA2, Config_VQA


def build_dataset_test(is_train, args, ta_perform=None):
    task = ta_perform or args.ta_perform
    if task == 'imgc':
        return CIFAR_CR(args.data_path, train=is_train, transform=build_img_transform(is_train, args),
                        download=False, if_class=True)
    if task == 'textc':
        return SST_CR(root=False, train=is_train, binary=True, if_class=True)
    if task == 'vqa':
        config = Config_VQA()
        config.proc(args)
        return VQA2(config, train=is_train)
    raise ValueError(task)


def build_dataset_train(is_train, tasks, args):
    return {task: build_dataset_test(is_train, args, task) for task in tasks}


def build_img_transform(is_train, args):
    resize_im = args.input_size > 32
    mean = (0.,0.,0.)
    std =  (1.,1.,1.)

    if is_train:
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            interpolation=args.train_interpolation,
            mean=mean,
            std=std,
        )
        # Preserve the entire image instead of randomly cropping a small region.
        transform.transforms[0] = transforms.Resize(
            (args.input_size, args.input_size), interpolation=3)
        return transform

    t = []
    if resize_im:
        crop_pct = 1
        size = int(args.input_size / crop_pct)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(args.input_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean, std))
    return transforms.Compose(t)


