import os
import collections
import multiprocessing
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Author: Ming Yan, The Ohio State University

FRAGMENT_SIZE = 5000
CHUNK_SIZE = 256       # fragments sent to a worker at a time


# ---------------------------------------------------------------------------
# Reference (per-base Python) implementations.
# Not used by GutEuk.py any more; kept as the definition the vectorised
# functions below are tested against, and for scripts that import them.
# ---------------------------------------------------------------------------
def kmerfrequency(x):
    # return dict of 4,5,6-mer frequency
    nucle = [1,2,3,4] # represent A,C,G,T
    four_mer = []
    for P1 in nucle:
        for P2 in nucle:
            for P3 in nucle:
                for P4 in nucle:
                    four_mer.append("".join([str(P1),str(P2),str(P3),str(P4)]))

    five_mer = []
    for P1 in nucle:
        for P2 in nucle:
            for P3 in nucle:
                for P4 in nucle:
                    for P5 in nucle:
                        five_mer.append("".join([str(P1),str(P2),str(P3),str(P4),str(P5)]))

    six_mer = []
    for P1 in nucle:
        for P2 in nucle:
            for P3 in nucle:
                for P4 in nucle:
                    for P5 in nucle:
                        for P6 in nucle:
                            six_mer.append("".join([str(P1),str(P2),str(P3),str(P4),str(P5),str(P6)]))

    four_mer_dict = {}
    for f in four_mer:
        four_mer_dict[f] = 0

    five_mer_dict = {}
    for f in five_mer:
        five_mer_dict[f] = 0

    six_mer_dict = {}
    for f in six_mer:
        six_mer_dict[f] = 0

    kmer_fre_dict = {}

    #sequence to list of kmer
    for kmer in [4, 5, 6]:
        if kmer == 4:
            kmer_dict_tmp = four_mer_dict
        elif kmer == 5:
            kmer_dict_tmp = five_mer_dict
        else:
            kmer_dict_tmp = six_mer_dict

        total_kmers = 0
        myseq = "".join([str(f) for f in x])
        kmers = [myseq[i:i+kmer] for i in range(len(myseq) - (kmer -1))]
        kmers_clean = [str(f).upper() for f in kmers if len(set(f).union(set("1234"))) == 4] # remove kmer that contains base other than A,T,G or C

        for kmer in kmers_clean:
            total_kmers += 1
            kmer_dict_tmp[kmer] += 1

        for i in kmer_dict_tmp:
            try:
                kmer_dict_tmp[i] = kmer_dict_tmp[i]/total_kmers
            except ZeroDivisionError:
                pass

        _ = {**kmer_dict_tmp, **kmer_fre_dict}
        kmer_fre_dict = _

    return list(kmer_fre_dict.values())


def nt2int(nt):
    nt = nt.upper()
    if nt == "A":
        return 1
    elif nt == "C":
        return 2
    elif nt == "G":
        return 3
    elif nt == "T":
        return 4
    else:
        return 0


def dna2int(dna):
    return list(map(nt2int, str(dna)))


def one_hot_encode_with_zero_handling(input_array):
    nsamples = input_array.shape[0]
    output_list = []
    for i, _  in enumerate(input_array):
        one_hot_encoded = np.zeros((input_array.shape[1], 4))

        for j, value in enumerate(input_array[i]):
            if value != 0:
                one_hot_encoded[j, value - 1] = 1

        output_list.append(one_hot_encoded)

    return np.array(output_list)

def dna2onehot(X):
    forward = one_hot_encode_with_zero_handling(X)
    return forward


def seq2kmerfrequency(X):
    inputs_list = []

    for f in range(len(X)):
        kmerfre = kmerfrequency(X[f,:])
        inputs_list.append(kmerfre)

    inputs_kmerfre = np.array(inputs_list).reshape(len(X), -1)
    return inputs_kmerfre


def chop_sequence(seq, fragment_size = 5000, sliding_window = 5000):
    """Chop a sequence into fragments of equal size"""
    return  [seq[i:i+fragment_size] for i in range(0, len(seq), sliding_window)]


# ---------------------------------------------------------------------------
# Vectorised preprocessing (bit-identical to the reference functions above)
# ---------------------------------------------------------------------------
_NT_LUT = np.zeros(256, dtype=np.uint8)
for _nt, _code in zip("ACGT", (1, 2, 3, 4)):
    _NT_LUT[ord(_nt)] = _code
    _NT_LUT[ord(_nt.lower())] = _code


def encode_fragment(seq):
    """Integer-encode one fragment (A,C,G,T -> 1..4, anything else -> 0) and
    zero-pad it on the right to FRAGMENT_SIZE. Same as dna2int + padding."""
    try:
        codes = _NT_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    except UnicodeEncodeError:
        codes = np.array(dna2int(seq), dtype=np.uint8)
    out = np.zeros(FRAGMENT_SIZE, dtype=np.uint8)
    out[:len(codes)] = codes
    return out


_KMER_COLUMNS = {6: (0, 4096), 5: (4096, 5120), 4: (5120, 5376)}


def kmer_frequency_batch(X):
    """Vectorised seq2kmerfrequency: rows of X (int codes 0-4) ->
    [6-mer | 5-mer | 4-mer] frequencies (5376 columns), each block in
    lexicographic ACGT order. k-mers containing a 0 are skipped; a row with
    no valid k-mer gets all zeros. Same float64 division as the reference,
    returned as float32 (what the models are fed). One row at a time, so the
    working arrays stay in cache."""
    X = np.asarray(X)
    B, L = X.shape
    out = np.zeros((B, 5376), dtype=np.float64)
    digits = X.astype(np.int32) - 1
    bases_ok = X > 0
    for b in range(B):
        d, okb = digits[b], bases_ok[b]
        for k in (4, 5, 6):
            n = L - k + 1
            if k == 4:
                code = d[:n] * 64 + d[1:n + 1] * 16 + d[2:n + 2] * 4 + d[3:n + 3]
                ok = okb[:n] & okb[1:n + 1] & okb[2:n + 2] & okb[3:n + 3]
            else:  # extend the (k-1)-mer starting at the same position by one base
                code = code[:n] * 4 + d[k - 1:k - 1 + n]
                ok = ok[:n] & okb[k - 1:k - 1 + n]
            total = int(ok.sum())
            if total:
                start, end = _KMER_COLUMNS[k]
                out[b, start:end] = np.bincount(code[ok], minlength=4 ** k) / total
    return out.astype(np.float32)


_BASES = np.arange(1, 5, dtype=np.uint8)


def onehot_fragment(x):
    """dna2onehot for one fragment: (L,) int codes -> (L, 4) float32; 0 -> all zeros."""
    return (x[:, None] == _BASES).astype(np.float32)


def fragment_record(seqid, seq, min_length):
    """Split one sequence into (fragment_id, origin, subsequence) exactly as
    GutEuk always has: skip if shorter than min_length; <= 5000 bp -> one
    zero-padded fragment; > 5000 bp -> floor(len/5000) fragments of 5000 bp
    (named <id>_1, <id>_2, ...), or just the first 5000 bp if there is only
    one; the remainder is dropped."""
    seqid = str(seqid)
    L = len(seq)
    if L < min_length:
        return []
    if L <= FRAGMENT_SIZE:
        return [(seqid, seqid, seq)]
    n = L // FRAGMENT_SIZE
    if n == 1:
        return [(seqid, seqid, seq[:FRAGMENT_SIZE])]
    return [(f"{seqid}_{f + 1}", seqid, seq[FRAGMENT_SIZE * f:FRAGMENT_SIZE * (f + 1)])
            for f in range(n)]


# ---------------------------------------------------------------------------
# model architecture
# ---------------------------------------------------------------------------
class model_kmerfre(nn.Module):
    def __init__(self):
        super().__init__()
        self.BATCH = 1


        self.fc = nn.Sequential(
            nn.Linear(5376, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, 48),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(48, 2)
        )


    def forward(self, kmerfre):
        x = self.fc(kmerfre.view(1,-1))
        return x

class model_cnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.BATCH = 1

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, (6, 4)), #tune
            nn.ReLU(),
            nn.Flatten(start_dim=2),
            nn.Conv1d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool1d(3),  # tune
            nn.BatchNorm1d(64),
            nn.Conv1d(64, 128, 3), # tune
            nn.ReLU(),
            nn.Conv1d(128, 256, 3), # tune
            nn.ReLU(),
            nn.MaxPool1d(3, ceil_mode = True),
            nn.BatchNorm1d(256),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        self.fc = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(64, 8),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(8, 2)
        )

    def forward(self, dna_forward):
        cnn_forward = self.conv(dna_forward)
        x = self.fc(cnn_forward)
        return x


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------
STAGE_LABELS = {1: ("prokaryotes", "eukaryotes"), 2: ("fungi", "protozoa")}
_MODELS = None


def load_models(stage):
    file_path = os.path.dirname(os.path.abspath(__file__))
    kmerfre = model_kmerfre()
    cnn = model_cnn()
    kmerfre.load_state_dict(torch.load(Path(f"{file_path}/model/stage{stage}-kmerfre.pth"))['model'])
    cnn.load_state_dict(torch.load(Path(f"{file_path}/model/stage{stage}-cnn.pth"))['model'])
    kmerfre.eval()
    cnn.eval()
    return kmerfre, cnn


def init_worker():
    """Load both stages once per process. One intra-op thread per process:
    parallelism comes from the worker processes, and a fixed thread count
    keeps the floating-point results identical on any machine."""
    global _MODELS
    torch.set_num_threads(1)
    _MODELS = {1: load_models(1), 2: load_models(2)}


def predict_fragments(stage, X, kmerfre_torch, index):
    """Same per-fragment (batch size 1) forward passes as before; the label is
    the argmax of the mean of the two models' softmax outputs."""
    kmerfre, cnn = _MODELS[stage]
    labels = STAGE_LABELS[stage]
    prediction = []
    with torch.inference_mode():
        for f in index:
            forward_input = torch.from_numpy(onehot_fragment(X[f])).view(1, 1, 5000, 4)
            kmerfre_input = kmerfre_torch[f]

            y_ce_cnn = cnn(forward_input)
            y_pred_cnn = torch.softmax(y_ce_cnn, dim=1)
            prediction_cnn = y_pred_cnn.detach().numpy()[0]

            y_ce_kmerfre = kmerfre(kmerfre_input)
            y_pred_kmerfre = torch.softmax(y_ce_kmerfre, dim=1)
            prediction_kmerfre = y_pred_kmerfre.detach().numpy()[0]

            predict = (prediction_cnn + prediction_kmerfre)/2
            prediction.append(labels[predict.argmax().item()])
    return prediction


def classify_chunk(chunk):
    """chunk: list of (fragment_id, origin, subsequence).
    Returns (stage1 labels, stage2 labels) for the chunk; stage2 is None for
    fragments called prokaryotic in stage 1."""
    if _MODELS is None:
        init_worker()
    X = np.stack([encode_fragment(seq) for _, _, seq in chunk])
    kmerfre_torch = torch.from_numpy(kmer_frequency_batch(X))

    stage1 = predict_fragments(1, X, kmerfre_torch, range(len(chunk)))
    euk = [i for i, p in enumerate(stage1) if p == "eukaryotes"]
    stage2 = [None] * len(chunk)
    for i, p in zip(euk, predict_fragments(2, X, kmerfre_torch, euk)):
        stage2[i] = p
    return stage1, stage2


def chunked(fragments, size=CHUNK_SIZE):
    chunk = []
    for frag in fragments:
        chunk.append(frag)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def classify_stream(fragments, threads):
    """Classify a stream of (fragment_id, origin, subsequence), yielding
    (fragment_id, origin, stage1, stage2) in input order. Chunks run on
    `threads` worker processes, with at most 2*threads chunks in flight so
    memory stays flat however large the input is."""
    chunks = chunked(fragments)
    if threads <= 1:
        for chunk in chunks:
            s1, s2 = classify_chunk(chunk)
            for (fid, origin, _), p1, p2 in zip(chunk, s1, s2):
                yield fid, origin, p1, p2
        return

    with multiprocessing.Pool(processes=threads, initializer=init_worker) as pool:
        pending = collections.deque()
        for chunk in chunks:
            pending.append(([(fid, origin) for fid, origin, _ in chunk],
                            pool.apply_async(classify_chunk, (chunk,))))
            while len(pending) >= 2 * threads:
                yield from _drain(pending.popleft())
        while pending:
            yield from _drain(pending.popleft())


def _drain(item):
    ids, res = item
    s1, s2 = res.get()
    for (fid, origin), p1, p2 in zip(ids, s1, s2):
        yield fid, origin, p1, p2
