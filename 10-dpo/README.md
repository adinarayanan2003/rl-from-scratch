# 10 — DPO

The closed form of project 9, and the thing it gives up.

**Done when**

- [ ] `notes.md` derives the DPO loss from Bradley-Terry plus a KL constraint, before the training run.
- [ ] DPO trained on the project 8 pairs beats the SFT model on held-out preferences.
- [ ] SimPO is trained on the same pairs, with no reference model.
- [ ] `notes.md` names one behavior neither policy can learn, because no pair contains it.

**Build**

Reuse the tiny decoder and the pairs. The DPO loss is a logistic loss on

`β log π(y+|x) / π_ref(y+|x) − β log π(y−|x) / π_ref(y−|x)`.

SimPO replaces the reference-adjusted reward with the average log-probability of the response, and uses a margin. Same data, same decoder size, different loss.

Do not sample new responses during training. That restriction is the point. If you want a behavior the pairs do not contain, this project cannot get you there. Project 11 can.

**Files**

```
dpo.py
simpo.py
train.py
plots/
notes.md
```

**Transfers forward**

Preference optimization is the alignment stage. It is not the reasoning stage. The next project samples new answers and keeps the ones a program accepts.

**Read**

Rafailov et al., DPO, especially the derivation that cancels the partition function. SimPO for the reference-free loss.
