"""
ecoc_lib.py - shared library for ECOC (Error-Correcting Output Codes)
=====================================================================
Local use:
    import ecoc_lib as ecoc

From a Jupyter notebook:
    import sys
    sys.path.append('<repository root>')
    import ecoc_lib as ecoc

Place the Hadamard matrix files in data/Hadamard/Matrixnpy/.
"""

import pathlib
import numpy as np
import itertools
import math
import glob
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

# Resolve paths relative to the location of ecoc_lib.py
_HERE = pathlib.Path(__file__).parent


# =============================================================================
# ECOC code generation
# =============================================================================

def nvR(n, M):
    """
    Build the n-vs-Rest (nvR) ECOC code.

    Returns the binary codeword table with one column per n-subset of the M classes.
    Each column is one binary classifier: the chosen n classes are positive (1),
    the rest negative (0).

    Parameters
    ----------
    n : int
        Number of positive classes
    M : int
        Total number of classes

    Returns
    -------
    Code : ndarray of shape (M, C(M,n))
        ECOC codeword table
    """
    c = list(itertools.combinations(np.arange(M), n))
    N = len(c)
    Code = np.zeros((M, N), dtype=np.int64)
    for k, group in enumerate(c):
        Code[list(group), k] = 1
    return Code


def half_vs_half(M):
    """
    Build the Half-vs-Half ECOC code (first half of the splits only).

    Uses the first C(M, M/2)/2 of the splits of M classes into M/2 vs M/2.

    Parameters
    ----------
    M : int
        Total number of classes (even)

    Returns
    -------
    Code : ndarray of shape (M, C(M, M/2)//2)
        ECOC codeword table
    """
    c = list(itertools.combinations(np.arange(M), M // 2))
    N = len(c) // 2
    Code = np.zeros((M, N), dtype=np.int64)
    for k, group in enumerate(c[:N]):
        Code[list(group), k] = 1
    return Code


def half_vs_half_equal_weight(M):
    """
    Build the equal-weight Half-vs-Half ECOC code.

    Chooses splits so that each class is positive and negative equally often.
    Uses the middle part of all C(M, M/2) splits, dropping the first and last quarters.

    Parameters
    ----------
    M : int
        Total number of classes (even)

    Returns
    -------
    Code : ndarray of shape (M, C(M, M/2)//2)
        ECOC codeword table
    """
    c = list(itertools.combinations(np.arange(M), M // 2))
    N = len(c)
    Code = np.zeros((M, N), dtype=np.int64)
    for k, group in enumerate(c):
        Code[list(group), k] = 1
    q = N // 4
    return np.c_[Code[:, :q], Code[:, N // 2: N - q]]


def logM_code(M):
    """
    Build the logarithmic code (LogM code).

    Codeword table in which each class index is written in binary with ceil(log2(M)) bits.

    Parameters
    ----------
    M : int
        Total number of classes (a power of 2 is recommended)

    Returns
    -------
    Code : ndarray of shape (M, ceil(log2(M)))
        ECOC codeword table
    """
    N = int(np.log2(M) + 0.9)
    Code = np.zeros((M, N), dtype=np.int8)
    for i in range(M):
        Code[i] = np.fromiter(format(i, f'{N:02d}b'), dtype=np.int8)
    return Code


# Alias for backward compatibility
LogMCode = logM_code


def hadamard_matrix(M, base_dir=None):
    """
    Load a precomputed Hadamard matrix.

    Parameters
    ----------
    M : int
        Size of the Hadamard matrix (number of classes)
    base_dir : str or None
        Directory containing the Hadamard .npy files.
        If None, uses data/Hadamard/Matrixnpy/ next to ecoc_lib.py.

    Returns
    -------
    H : ndarray
        Hadamard matrix
    """
    if base_dir is None:
        base_dir = _HERE / 'data' / 'Hadamard' / 'Matrixnpy'
    files = glob.glob(str(pathlib.Path(base_dir) / f'had.{M}.*'))
    if not files:
        raise FileNotFoundError(f'Hadamard matrix for M={M} not found in {base_dir}')
    H = np.load(files[0])
    if H.shape == (M, M):
        # Some files (M=20, 36, 52, ...) store a full, unnormalized M x M
        # Hadamard matrix in 0/1 form. Return the same (M, M-1) Hadamard code
        # as the other files: complement rows so that column 0 is constant,
        # then drop that column.
        H = H.astype(int).copy()
        rowflip = H[:, 0] == 0
        H[rowflip] = 1 - H[rowflip]
        H = H[:, 1:]
    return H


# Alias for backward compatibility
HadmardMatrix = hadamard_matrix


# =============================================================================
# Label / code conversion utilities
# =============================================================================

def label_gen(M, D):
    """
    Build a label array for M classes with D samples each.

    Parameters
    ----------
    M : int
        Number of classes
    D : int
        Samples per class

    Returns
    -------
    y : ndarray of shape (M*D,), dtype=int
        Class labels [0, 0, ..., 1, 1, ..., M-1, M-1, ...]
    """
    y = np.zeros(M * D, dtype=int)
    for m in range(1, M):
        y[m * D:(m + 1) * D] = m
    return y


def y2Code(y, code):
    """
    Convert class labels to ECOC codewords.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Class labels (0 to M-1)
    code : ndarray of shape (M, N_codes)
        ECOC codeword table

    Returns
    -------
    y_code : ndarray of shape (n_samples, N_codes)
        Codeword of each sample
    """
    y = np.asarray(y)
    y_code = np.zeros((len(y), code.shape[1]), dtype=int)
    for i in range(y.max() + 1):
        y_code[y == i] = code[i]
    return y_code


def check_unique_rows(arr):
    """
    Check whether all rows of a 2-D array are unique.

    Parameters
    ----------
    arr : array-like of shape (n_rows, n_cols)
        Array to check

    Returns
    -------
    bool
        True if all rows are unique
    """
    rows = [tuple(row) for row in arr]
    return len(rows) == len(set(rows))


# =============================================================================
# ECOC decoding
# =============================================================================

def decode_ecoc(y_pred, code, M):
    """
    ECOC decoding by a sum of log-probabilities.

    Sums log1p of each binary classifier's output probability and predicts
    the class with the largest total. Same implementation as the original
    notebook's DecodeECOC.

    Parameters
    ----------
    y_pred : ndarray of shape (n_samples, N_codes)
        Positive-class probability of each binary classifier (0 to 1)
    code : ndarray of shape (M, N_codes)
        ECOC codeword table
    M : int
        Number of classes

    Returns
    -------
    y : ndarray of shape (n_samples,)
        Predicted class labels
    """
    y_prob = np.zeros((y_pred.shape[0], y_pred.shape[1], 2))
    y_prob[:, :, 1] = y_pred
    y_prob[:, :, 0] = 1 - y_pred
    y_prob = np.log1p(y_prob)
    Y_pred = np.zeros((M, y_pred.shape[0]))
    for m in range(M):
        for bit in range(2):
            Y_pred[m] += np.sum(y_prob[:, code[m] == bit, bit], axis=1)
    return np.argmax(Y_pred, axis=0)


def decode_ecoc_sum(y_pred, code, M):
    """
    ECOC decoding by a sum of probabilities (sum voting).

    Sums the binary classifiers' output probabilities and predicts the class
    with the largest total.

    Parameters
    ----------
    y_pred : ndarray of shape (n_samples, N_codes)
        Positive-class probability of each binary classifier (0 to 1)
    code : ndarray of shape (M, N_codes)
        ECOC codeword table
    M : int
        Number of classes

    Returns
    -------
    y : ndarray of shape (n_samples,)
        Predicted class labels
    """
    y_prob = np.empty((y_pred.shape[0], y_pred.shape[1], 2), dtype=np.float32)
    y_prob[:, :, 1] = y_pred
    y_prob[:, :, 0] = 1 - y_pred
    Y_pred = np.zeros((M, y_pred.shape[0]))
    for m in range(M):
        for bit in range(2):
            Y_pred[m] += np.sum(y_prob[:, code[m] == bit, bit], axis=1)
    return np.argmax(Y_pred, axis=0)


# Aliases for backward compatibility
DecodeECOC = decode_ecoc
DecodeECOC_sum = decode_ecoc_sum


# =============================================================================
# Training and prediction
# =============================================================================

def train_and_predict(x_train, x_test, y_train_code_n):
    """
    Train one binary classifier and return the positive-class probability on the test data.

    Intended to be run in parallel with joblib.Parallel.

    Parameters
    ----------
    x_train : ndarray of shape (n_train, n_features)
        Training features
    x_test : ndarray of shape (n_test, n_features)
        Test features
    y_train_code_n : ndarray of shape (n_train,)
        Binary labels (0 or 1)

    Returns
    -------
    proba : ndarray of shape (n_test,)
        Predicted probability of the positive class (class 1)
    """
    model = LogisticRegression(penalty=None, max_iter=10000)
    model.fit(x_train, y_train_code_n)
    return model.predict_proba(x_test)[:, 1]


def train_ecoc(x_train, x_test, y_train, code, n_jobs=-1):
    """
    Train all binary classifiers of an ECOC in parallel and return the
    matrix of predicted probabilities on the test data.

    Parameters
    ----------
    x_train : ndarray of shape (n_train, n_features)
        Training features
    x_test : ndarray of shape (n_test, n_features)
        Test features
    y_train : ndarray of shape (n_train,)
        Class labels (0 to M-1)
    code : ndarray of shape (M, N_codes)
        ECOC codeword table
    n_jobs : int, default=-1
        Number of parallel jobs (-1 uses all CPUs)

    Returns
    -------
    y_pred : ndarray of shape (n_test, N_codes)
        Positive-class predicted probability of each binary classifier
    """
    y_code = y2Code(y_train, code)
    N_codes = code.shape[1]
    results = Parallel(n_jobs=n_jobs)(
        delayed(train_and_predict)(x_train, x_test, y_code[:, n])
        for n in range(N_codes)
    )
    return np.column_stack(results)


# =============================================================================
# Synthetic data generation
# =============================================================================

def data_gen(M, D, var, seed, label='train'):
    """
    Generate M-class multivariate Gaussian data.

    The mean of class m is the unit vector e_m in M dimensions.
    The covariance matrix is var * I_M.

    Parameters
    ----------
    M : int
        Number of classes (also the feature dimension)
    D : int
        Samples per class
    var : float
        Variance of each dimension
    seed : int
        Random seed (used when label='train')
    label : str, default='train'
        'train' uses seed; anything else fixes seed=1

    Returns
    -------
    data : ndarray of shape (M*D, M)
        Generated data
    post_proba : ndarray of shape (M*D, M)
        True posterior probabilities
    """
    from scipy.stats import multivariate_normal as mvn
    mean = np.eye(M)
    cov = np.eye(M) * var
    np.random.seed(seed if label == 'train' else 1)

    data = np.zeros((D * M, M))
    post_proba = np.zeros((D * M, M))

    for m in range(M):
        data[m * D:(m + 1) * D] = mvn(mean[m], cov).rvs(size=D)
        for mm in range(M):
            post_proba[m * D:(m + 1) * D, mm] = mvn.pdf(
                data[m * D:(m + 1) * D], mean=mean[mm], cov=cov
            )

    post_proba = (post_proba.T / post_proba.sum(1)).T
    return data, post_proba


# =============================================================================
# Dataset loaders
# =============================================================================

def correct_orientation_and_flatten(images):
    """
    Fix the orientation of EMNIST images and flatten them.

    EMNIST stores images transposed, so a transpose is needed.

    Parameters
    ----------
    images : ndarray of shape (n, 28, 28) or (n, 784)
        EMNIST image data

    Returns
    -------
    corrected : ndarray of shape (n, 784)
        Corrected, flattened images
    """
    n = images.shape[0]
    return images.reshape(n, 28, 28).transpose(0, 2, 1).reshape(n, -1)


def load_and_sample_mnist(M, D_train, D_test, seed=0):
    """
    Load MNIST and sample M classes.

    Parameters
    ----------
    M : int
        Number of classes to use (digits 0 to M-1)
    D_train : int
        Training samples per class
    D_test : int
        Test samples per class
    seed : int, default=0
        Random seed

    Returns
    -------
    x_train, y_train, x_test, y_test : ndarray
        Sampled data (x normalized, shape (n, 784))
    """
    from tensorflow.keras.datasets import mnist
    np.random.seed(seed)

    (x_tr_full, y_tr_full), (x_te_full, y_te_full) = mnist.load_data()
    x_tr_full = x_tr_full.reshape(-1, 784).astype(np.float32) / 255.0
    x_te_full = x_te_full.reshape(-1, 784).astype(np.float32) / 255.0

    tr_idx, te_idx = [], []
    for m in range(M):
        tr_cls = np.where(y_tr_full == m)[0]
        te_cls = np.where(y_te_full == m)[0]
        tr_idx.extend(np.random.choice(tr_cls, D_train, replace=False))
        te_idx.extend(np.random.choice(te_cls, D_test, replace=False))

    return (
        x_tr_full[tr_idx], y_tr_full[tr_idx],
        x_te_full[te_idx], y_te_full[te_idx],
    )


def load_emnist_letters_full():
    """
    Load the full EMNIST Letters dataset and return orientation-corrected features.

    Downloaded with torchvision on the first call.

    Returns
    -------
    x_train_full : ndarray of shape (124800, 784)
    y_train_full : ndarray of shape (124800,)  labels 0-25 (A-Z)
    x_test_full  : ndarray of shape (20800, 784)
    y_test_full  : ndarray of shape (20800,)
    """
    import torch
    import torchvision
    from torchvision import datasets, transforms

    transform = transforms.ToTensor()
    train_ds = datasets.EMNIST(root='./data', split='letters', train=True,
                               download=True, transform=transform)
    test_ds  = datasets.EMNIST(root='./data', split='letters', train=False,
                               download=True, transform=transform)

    def _to_numpy(ds):
        loader = torch.utils.data.DataLoader(ds, batch_size=len(ds))
        imgs, labels = next(iter(loader))
        imgs = imgs.squeeze(1).numpy()  # (n, 28, 28)
        return correct_orientation_and_flatten(imgs), labels.numpy() - 1  # 0-indexed

    x_tr, y_tr = _to_numpy(train_ds)
    x_te, y_te = _to_numpy(test_ds)
    return x_tr, y_tr, x_te, y_te


def sample_emnist_letters(x_full, y_full, M, D, seed):
    """
    Sample M classes with D samples each from the full EMNIST Letters data.

    Parameters
    ----------
    x_full : ndarray of shape (n_total, 784)
        Features of all samples
    y_full : ndarray of shape (n_total,)
        Labels of all samples (0-25)
    M : int
        Number of classes to use (the first M letters from A)
    D : int
        Samples per class
    seed : int
        Random seed

    Returns
    -------
    x, y : ndarray
        Sampled data
    """
    np.random.seed(seed)
    indices = []
    for m in range(M):
        cls_idx = np.where(y_full == m)[0]
        indices.extend(np.random.choice(cls_idx, D, replace=False))
    return x_full[indices], y_full[indices]


def get_subset_data(X_all, y_all, M, classes_sorted):
    """
    Extract the first M classes from a multiclass dataset.

    For real datasets such as LetterRecognition.

    Parameters
    ----------
    X_all : ndarray of shape (n_total, n_features)
    y_all : array-like of shape (n_total,)
    M : int
        Number of classes to use
    classes_sorted : list
        Sorted list of class labels (e.g. ['A','B',...,'Z'])

    Returns
    -------
    X_sub, y_sub : ndarray
        Data of the first M classes (y as 0-indexed integers)
    """
    y_all = np.asarray(y_all)
    target_classes = classes_sorted[:M]
    label_map = {cls: i for i, cls in enumerate(target_classes)}
    mask = np.isin(y_all, target_classes)
    X_sub = X_all[mask]
    y_sub = np.array([label_map[c] for c in y_all[mask]])
    return X_sub, y_sub


def stratified_split(X, y, M, D_train, seed):
    """
    Stratified train/test split of M-class data, standardized with StandardScaler.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,), dtype=int
        Class labels (0 to M-1)
    M : int
        Number of classes
    D_train : int
        Training samples per class
    seed : int
        Random seed

    Returns
    -------
    x_train, x_test, y_train, y_test : ndarray
        Standardized split data
    """
    from sklearn.preprocessing import StandardScaler

    np.random.seed(seed)
    tr_idx, te_idx = [], []
    for m in range(M):
        cls_idx = np.where(y == m)[0]
        chosen = np.random.choice(cls_idx, D_train, replace=False)
        tr_idx.extend(chosen)
        te_idx.extend(np.setdiff1d(cls_idx, chosen))

    scaler = StandardScaler()
    x_train = scaler.fit_transform(X[tr_idx])
    x_test  = scaler.transform(X[te_idx])
    return x_train, x_test, y[tr_idx], y[te_idx]


# =============================================================================
# Utilities
# =============================================================================

def truncate_to_msd(n, divisor=50):
    """
    Truncate n/divisor to its most significant digit, giving the step size for code sizes.

    Example: n=5891, divisor=50 -> 5891/50=117.82 -> 100

    Parameters
    ----------
    n : int
        Total number of columns of the code matrix
    divisor : int, default=50
        Scale factor (usually the number of trials K)

    Returns
    -------
    step : int
        Step size
    """
    if n == 0:
        return 0
    scaled = n / divisor
    power = math.floor(math.log10(scaled))
    d = 10 ** power
    return int((scaled // d) * d)


def error_rate(y_true, y_pred):
    """
    Compute the error rate (1 - accuracy).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
    y_pred : array-like of shape (n_samples,)

    Returns
    -------
    float
        Error rate (0 to 1)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.mean(y_true != y_pred)
