import os


class Path(object):
    @staticmethod
    def db_root_dir(dataset):
        if dataset == 'COD10K':
            return './dataset/COD10K/'
        elif dataset == 'MoCA':
            candidates = [
                './dataset/MoCA-Mask/',
                './dataset/MoCA-Mask-Pseudo/',
                './Dataset/MoCA_Video/',
            ]
            for root in candidates:
                if os.path.isdir(root):
                    return root
            print('MoCA dataset root not found. Tried: {}'.format(candidates))
            raise NotImplementedError
        elif dataset == 'CAD2016':
            return './dataset/CAD2016/CamouflagedAnimalDataset/'
        else:
            print('Dataset {} not available.'.format(dataset))
            raise NotImplementedError
