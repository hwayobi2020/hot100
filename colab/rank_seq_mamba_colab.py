"""핫100 순위의 열을 끝까지 만들어 내는 모형(맘바, LSTM). 코랩에서 돌린다.
열: [들어온 때의 5년 묶음, 1주째 순위, 2주째 순위, ..., 끝]
학습: 2022-01-01 전에 들어온 곡(RS_TRAIN_FROM을 주면 그날부터). 시험: 2022-01-01 ~ 2025-08-31에 들어온 곡 가운데 끝난 곡.
시험 곡은 1주째 순위까지만 보여 주고 머문 주 수를 맞히게 한다(RS_KS로 바꿀 수 있다).
결과는 화면에 찍고 result/rank_seq_mamba_out.txt 로 저장한다.
"""
# 설정. 바꿔 가며 돌릴 값은 여기에만 있다.
import os
EPOCHS  = int(os.environ.get("RS_EPOCHS", 40))    # 학습 바퀴 수
HIDDEN  = int(os.environ.get("RS_HIDDEN", 128))   # 모형 너비
LAYERS  = int(os.environ.get("RS_LAYERS", 4))     # 층 수
BATCH   = int(os.environ.get("RS_BATCH", 512))    # 한 묶음의 곡 수
SAMPLES = int(os.environ.get("RS_SAMPLES", 50))   # 곡마다 열을 몇 번 만들어 낼지
LIMIT   = int(os.environ.get("RS_LIMIT", 0))      # 0이 아니면 학습 곡을 이만큼만 쓴다(시험용)
KS      = [int(x) for x in os.environ.get("RS_KS", "1").split(",") if x]   # 시험 곡을 몇 주째까지 보여 줄지. 비우면 학습만 한다.
VAL     = float(os.environ.get("RS_VAL", 0.1))    # 학습 곡 가운데 이 몫은 배우지 않고 떼어 두어 손실만 잰다(확인용 곡)
TRAIN_FROM = os.environ.get("RS_TRAIN_FROM", "")  # 예: 2015-01-01. 비우면 1958년부터 다 쓴다.
MAXW    = 63                                      # 순위 낱말은 63개까지. 더 긴 곡은 자른다.
CSV     = "hot-100-current.csv"
URL     = "https://raw.githubusercontent.com/utdata/rwd-billboard-data/main/data-out/hot-100-current.csv"

import sys, time, warnings, logging
import torch, torch.nn as nn
from transformers import MambaConfig, MambaForCausalLM
import numpy as np, pandas as pd
try:
    import mambapy  # noqa  있으면 학습 때 열을 한 칸씩 돌지 않고 한꺼번에 계산한다(pip install mambapy)
    USE_MAMBAPY = True
except Exception:
    USE_MAMBAPY = False
warnings.filterwarnings("ignore"); logging.getLogger("transformers").setLevel(logging.ERROR)
torch.manual_seed(0); np.random.seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("장치:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| mambapy", "있음" if USE_MAMBAPY else "없음(느린 길)")

# 자료. 같은 폴더에 hot-100-current.csv를 올려 두면 그것을 쓰고, 없으면 공개 원본에서 받는다.
d = pd.read_csv(CSV if os.path.exists(CSV) else URL)
d["key"] = d.performer + " - " + d.title
d = d.sort_values(["key", "chart_week"])
last_week = d.chart_week.max()
print("주", d.chart_week.nunique(), d.chart_week.min(), "~", last_week, "| 곡", d.key.nunique())

PAD, END, P0 = 0, 101, 102
NP = (2020 - 1955) // 5 + 1
V = P0 + NP
L = MAXW + 2

def period(w):
    return P0 + (min(int(w[:4]), 2024) - 1955) // 5

g = d.groupby("key")
ranks = g.current_week.apply(list); first = g.chart_week.min(); last = g.chart_week.max()
songs = []
for k in ranks.index:
    r = ranks[k]; cens = (last[k] == last_week) or (len(r) > MAXW)
    songs.append((k, first[k], len(r), cens, [period(first[k])] + r[:MAXW] + ([] if cens else [END])))
train = [s for s in songs if TRAIN_FROM <= s[1] < "2022-01-01"]
test = [s for s in songs if "2022-01-01" <= s[1] <= "2025-08-31" and not s[3]]
if LIMIT: train = train[::max(1, len(train) // LIMIT)]
perm = np.random.RandomState(0).permutation(len(train)); nv = int(len(train) * VAL)
val = [train[i] for i in sorted(perm[:nv])]; train = [train[i] for i in sorted(perm[nv:])]
one_week = lambda rows: 100 * np.mean([s[2] == 1 for s in rows if not s[3]])
SPAN = f"학습 곡 {len(train)}개({min(s[1] for s in train)} ~ {max(s[1] for s in train)}에 들어온 곡, 1주만 있다 나간 곡 {one_week(train):.0f}%), " \
       f"확인용 곡 {len(val)}개(같은 기간에서 무작위로 떼어 배우지 않은 곡), " \
       f"시험 곡 {len(test)}개(끝난 곡만, 1주만 있다 나간 곡 {one_week(test):.0f}%)"
print(SPAN + f", 낱말 {V}개")

def pack(rows):
    x = np.zeros((len(rows), L), dtype=np.int64)
    for i, s in enumerate(rows): x[i, :len(s[4])] = s[4]
    return torch.tensor(x)

Xtr = pack(train); Xva = pack(val)
LOG = []                                                # 학습 기록. 결과 파일에도 적는다.

class LSTMLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, HIDDEN, padding_idx=PAD)
        self.rnn = nn.LSTM(HIDDEN, HIDDEN, LAYERS, batch_first=True)
        self.out = nn.Linear(HIDDEN, V)
    def forward(self, x):
        o, _ = self.rnn(self.emb(x)); return self.out(o)

def make_mamba():
    cfg = MambaConfig(vocab_size=V, hidden_size=HIDDEN, num_hidden_layers=LAYERS, state_size=16, expand=2, conv_kernel=4,
                      pad_token_id=PAD, bos_token_id=PAD, eos_token_id=END, use_mambapy=USE_MAMBAPY)
    return MambaForCausalLM(cfg)

def logits_of(model, x):
    return model(x) if isinstance(model, LSTMLM) else model(input_ids=x).logits

def fit(model, name):
    model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    lossf = nn.CrossEntropyLoss(ignore_index=PAD)
    n = len(Xtr); t0 = time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0.0; cnt = 0
        # 묶음은 바퀴마다 무작위로 섞어 만든다. 길이가 비슷한 곡끼리 묶으면 1주짜리 곡만 든 묶음이 생기고,
        # 묶음마다 손실을 평균하므로 짧은 곡의 "끝" 낱말이 긴 곡의 낱말보다 훨씬 무겁게 들어간다(12-01에 고침).
        order = torch.randperm(n)
        for j in range(0, n, BATCH):
            b = Xtr[order[j:j + BATCH]]
            w = int((b != PAD).sum(1).max()); b = b[:, :w].to(DEV)
            lg = logits_of(model, b[:, :-1])
            loss = lossf(lg.reshape(-1, V), b[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            m = int((b[:, 1:] != PAD).sum()); tot += loss.item() * m; cnt += m
        sched.step()
        if ep == 0 or (ep + 1) % 5 == 0 or ep + 1 == EPOCHS:
            LOG.append(f"  {name} {ep + 1}/{EPOCHS}바퀴 학습 곡 손실 {tot / cnt:.4f}, 확인용 곡 손실 {held_out_loss(model):.4f} ({time.time() - t0:.0f}초)")
            print(LOG[-1], flush=True)
    return model

@torch.no_grad()
def held_out_loss(model):
    # 배우지 않은 확인용 곡에서 잰 손실. 학습 곡 손실만 내려가고 이 값이 오르면 학습 곡을 외우는 것이다.
    if len(Xva) == 0: return float("nan")
    model.eval(); tot = 0.0; cnt = 0
    for i in range(0, len(Xva), 1024):
        b = Xva[i:i + 1024]; w = int((b != PAD).sum(1).max()); b = b[:, :w].to(DEV)
        lg = logits_of(model, b[:, :-1])
        tot += nn.functional.cross_entropy(lg.reshape(-1, V), b[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum").item()
        cnt += int((b[:, 1:] != PAD).sum())
    return tot / cnt

@torch.no_grad()
def sample_lengths(model, prefix, S):
    # prefix: (곡 수, k+1) 낱말. 곡마다 S번 이어 만들어 전체 주 수(최대 MAXW)를 돌려준다.
    # 만든 열에서 끝 표시가 처음 나온 자리로 주 수를 센다. 0번 자리는 5년 묶음 낱말이다.
    model.eval()
    n, k1 = prefix.shape
    out = np.full((n, S), MAXW, dtype=np.int64)
    step = max(1, 8192 // S)
    for a in range(0, n, step):
        x = prefix[a:a + step].repeat_interleave(S, 0).to(DEV)
        if isinstance(model, LSTMLM):
            seq = lstm_generate(model, x)
        else:                                           # 앞 칸의 상태를 넘겨 가며 한 칸씩 만든다(매번 처음부터 다시 돌지 않음)
            seq = model.generate(input_ids=x, do_sample=True, max_length=MAXW + 2, eos_token_id=END, pad_token_id=PAD,
                                 suppress_tokens=SUPPRESS, use_cache=True, top_k=0)   # top_k=0: LSTM처럼 낱말 전체에서 고른다(기본값은 위 50개)
        is_end = seq == END
        pos = torch.where(is_end.any(1), is_end.float().argmax(1), torch.full((len(seq),), MAXW + 1, device=seq.device))
        out[a:a + step] = torch.clamp(pos - 1, max=MAXW).view(-1, S).cpu().numpy()
    return out

SUPPRESS = [PAD] + list(range(P0, V))

def lstm_generate(model, x):
    o, st = model.rnn(model.emb(x)); lg = model.out(o[:, -1])
    seq = [x]; done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for _ in range(x.shape[1], MAXW + 2):
        lg = lg.float(); lg[:, SUPPRESS] = -1e9
        nxt = torch.multinomial(torch.softmax(lg, -1), 1).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt); done |= nxt == END
        seq.append(nxt[:, None])
        if bool(done.all()): break
        o, st = model.rnn(model.emb(nxt[:, None]), st); lg = model.out(o[:, -1])
    return torch.cat(seq, 1)

models = {}
for name, mk in (("LSTM", LSTMLM), ("맘바", make_mamba)):
    m = mk(); LOG.append(f"{name} 매개변수 {sum(p.numel() for p in m.parameters()):,}개"); print(LOG[-1])
    models[name] = fit(m, name)

def baseline(k):
    # 학습 곡 가운데 2015년 뒤에 들어와 k주째에 같은 순위대(10위 단위)에 있던 곡의 머문 주 수 중앙값
    tab = {}
    for s in train:
        if s[1] >= "2015-01-01" and s[2] >= k and not s[3]:
            tab.setdefault((s[4][k] - 1) // 10, []).append(min(s[2], MAXW))
    # 함께 돌려주는 것: 그 순위대에서 k주째를 끝으로 나간 곡의 몫(다음 주에 끝날 확률의 기준)
    return {b: float(np.median(v)) for b, v in tab.items()}, {b: float(np.mean(np.array(v) == k)) for b, v in tab.items()}

lines = [f"설정: 바퀴 {EPOCHS}, 너비 {HIDDEN}, 층 {LAYERS}, 묶음 {BATCH}, 만든 횟수 {SAMPLES}, 장치 {DEV}",
         SPAN + f", 자료 끝 {last_week}"] + LOG
for k in KS:
    rows = [s for s in test if s[2] >= k]
    act = np.array([min(s[2], MAXW) for s in rows])
    pre = torch.tensor([s[4][:k + 1] for s in rows])
    base, base1 = baseline(k); allmed = float(np.median(list(base.values())))
    pb = np.array([base.get((s[4][k] - 1) // 10, allmed) for s in rows])
    y1 = (act <= k).astype(float)
    pb1 = np.array([base1.get((s[4][k] - 1) // 10, float(np.mean(list(base1.values())))) for s in rows])
    lines.append(f"\n[{k}주째까지 보고 머문 주 수 맞히기] 시험 곡 {len(rows)}개, 실제 중앙값 {np.median(act):.0f}주, 평균 {act.mean():.1f}주, 다음 주에 끝난 곡 {100 * y1.mean():.0f}%")
    lines.append(f"  기준(같은 순위대의 중앙값): 평균 {np.abs(pb - act).mean():.2f}주 틀림, 순위 상관 {pd.Series(pb).corr(pd.Series(act), method='spearman'):.3f}, "
                 f"다음 주에 끝난다고 본 몫 {100 * pb1.mean():.0f}%, 그 확률의 오차(브라이어) {np.mean((pb1 - y1) ** 2):.3f}")
    for name, m in models.items():
        ln = sample_lengths(m, pre, SAMPLES); pm = np.median(ln, 1); p1 = (ln <= k).mean(1)
        lines.append(f"  {name}: 평균 {np.abs(pm - act).mean():.2f}주 틀림, 순위 상관 {pd.Series(pm).corr(pd.Series(act), method='spearman'):.3f}, "
                     f"만든 열의 평균 길이 {ln.mean():.1f}주, 다음 주에 끝난다고 본 몫 {100 * p1.mean():.0f}%, "
                     f"그 확률의 오차(브라이어) {np.mean((p1 - y1) ** 2):.3f}")
    lines.append(f"  다음 주에 끝날 확률을 늘 {100 * y1.mean():.0f}%라고 했을 때의 오차(브라이어) {np.mean((y1.mean() - y1) ** 2):.3f}")
print("\n".join(lines))
OUT = os.environ.get("RS_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "result"); os.makedirs(OUT, exist_ok=True)
NAME = "rank_seq_mamba_out" + (f"_from{TRAIN_FROM[:4]}" if TRAIN_FROM else "") + f"_w{HIDDEN}x{LAYERS}.txt"
open(os.path.join(OUT, NAME), "w", encoding="utf-8").write("\n".join(lines) + "\n")
