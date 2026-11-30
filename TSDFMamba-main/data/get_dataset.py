from scipy.io import loadmat
import numpy as np

def get_Farmland_dataset():
    data_set_before = loadmat(r'./datasets/Farmland/farm06.mat')['imgh']
    data_set_after = loadmat(r'./datasets/Farmland/farm07.mat')['imghl']
    ground_truth = loadmat(r'./datasets/Farmland/label.mat')['label']

    img1 = data_set_before.astype('float32')
    img2 = data_set_after.astype('float32')
    gt = ground_truth.astype('float32')

    return img1, img2, gt



def get_River_dataset():
    data_set_before = loadmat(r'./datasets/river/river_before.mat')['river_before']
    data_set_after = loadmat(r'./datasets/river/river_after.mat')['river_after']
    ground_truth = loadmat(r'./datasets/river/groundtruth.mat')['lakelabel_v1']

    img1 = data_set_before.astype('float32')
    img2 = data_set_after.astype('float32')
    gt = ground_truth.astype('float32')/255.0

    return img1, img2, gt


def get_USA_dataset():

    data_set_before = loadmat('./datasets/USA/Sa1.mat')['T1']
    data_set_after = loadmat('./datasets/USA/Sa2.mat')['T2']
    gt = loadmat('./datasets/USA/SaGT.mat')['GT']
    gt = np.where(gt == 1, 2, np.where(gt == 2, 1, gt))
    gt = gt-1

    img1 = data_set_before.astype('float32')
    img2 = data_set_after.astype('float32')
    gt = gt.astype('float32')


    return img1, img2, gt


def get_Hermiston_dataset():
    data_set_before = loadmat(r'./datasets/hermiston/hermiston2004.mat')['HypeRvieW']
    data_set_after = loadmat(r'./datasets/hermiston/hermiston2007.mat')['HypeRvieW']
    ground_truth = loadmat(r'./datasets/hermiston/rdChangesHermiston_5classes.mat')['gt5clasesHermiston']

    img1 = data_set_before.astype('float32')
    img2 = data_set_after.astype('float32')
    gt = ground_truth.astype('float32')
    gt[gt > 1.0] = 1.0

    return img1, img2, gt




def get_dataset(current_dataset):
    if current_dataset == 'Farmland':
        return get_Farmland_dataset()
    elif current_dataset == 'GF5B':
        return get_GF5B_dataset()
    elif current_dataset == 'River':
        return get_River_dataset()
    #elif current_dataset == 'USA':
        return get_USA_dataset()
    elif current_dataset == 'USA':
        return get_Hermiston_dataset()
    elif current_dataset == 'BayArea':
        return get_BayArea_dataset()
    elif current_dataset == 'SantaBarbara':
        return get_SantaBarbara_dataset()

