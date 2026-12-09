"""Recurrent baselines on Protocol A (third review: GRU and LSTM, larger budget).
A one-layer GRU (32 units) maps the standardised raw signals V, I, T at 1 Hz to SoC, as in
the recurrent estimators trained on this data set.  It is trained on the 25 Protocol-A
training recordings (random 600 s windows, 1500 windows per epoch, 25 epochs, Adam 2e-3,
3 seeds) and run causally over each whole test recording from its first sample.
Scenarios S0, S2 and S3 are scored (S1 changes nothing for a regressor without an initial
state).  Writes .cache/rev/side_gru.csv."""
import os, time
import numpy as np, pandas as pd
import torch
import common as C
import experiment as X

W = os.environ['CS_WORKDIR']
OUT = f"{W}/.cache/rev3/side_rnn.csv"
torch.set_num_threads(1)


class Net(torch.nn.Module):
    def __init__(self, h=64, cell='GRU'):
        super().__init__()
        self.gru = (torch.nn.GRU if cell == 'GRU' else torch.nn.LSTM)(3, h, num_layers=2, batch_first=True)
        self.head = torch.nn.Linear(h, 1)

    def forward(self, x):
        o, _ = self.gru(x)
        return self.head(o).squeeze(-1)


def run(seeds=(0, 1, 2), epochs=40, L=900, per_epoch=1500, bs=32, cells=('GRU', 'LSTM')):
    recs = C.load_standard()
    train = [r for r in recs if r['prof'] in C.TRAIN_P]
    test = [r for r in recs if r['prof'] not in C.TRAIN_P]
    Z = np.vstack([np.column_stack([r['V'], r['I'], r['T']]) for r in train])
    mu, sd = Z.mean(0), Z.std(0)
    prep = lambda V, I, T: ((np.column_stack([V, I, T]) - mu) / sd).astype(np.float32)
    trX = [prep(r['V'], r['I'], r['T']) for r in train]
    trY = [r['soc'].astype(np.float32) for r in train]
    lens = np.array([len(y) for y in trY])
    rows = []
    for cell in cells:
     for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net(cell=cell)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(epochs):
            for _ in range(per_epoch // bs):
                ri = rng.choice(len(trX), bs, p=lens / lens.sum())
                st = [0 if rng.random() < 0.25 else rng.integers(0, lens[i] - L) for i in ri]
                xb = torch.from_numpy(np.stack([trX[i][s:s + L] for i, s in zip(ri, st)]))
                yb = torch.from_numpy(np.stack([trY[i][s:s + L] for i, s in zip(ri, st)]))
                loss = torch.mean((net(xb)[:, 60:] - yb[:, 60:]) ** 2)   # 60 s burn-in per window
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            for sname in ('S0 nominal', 'S2 current offset +0.1 A', 'S3 combined + noise'):
                sc = X.SCENARIOS[sname]
                for r in test:
                    Vc, Ic = X.corrupt(r, sc, 1000 + r['id'])
                    y = net(torch.from_numpy(prep(Vc, Ic, r['T']))[None])[0].numpy()
                    err = np.abs(np.clip(y, 0, 1) - r['soc'])
                    rows.append(dict(cell=cell, seed=seed, scenario=sname, temp=r['temp'], prof=r['prof'], n=len(err),
                                     SSE=np.sum(err ** 2), MaxAE=100 * err.max(), P95=100 * np.percentile(err, 95)))
        d = pd.DataFrame([q for q in rows if q['seed'] == seed and q['cell'] == cell])
        print(cell, seed, f'{time.time() - t0:.0f}s',
              d.groupby('scenario').apply(lambda g: 100 * np.sqrt(g.SSE.sum() / g.n.sum()),
                                          include_groups=False).round(2).to_dict(), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    return out


if __name__ == '__main__' or not os.path.exists(OUT):
    gru = run()
