"""Reader study statistics: pair agreement and cluster-robust confidence intervals."""
import json, itertools, sys, numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
R = json.load(open(sys.argv[1]))
y = np.array([int(r['true_label'] == r['diagnosis_label']) for r in R]); n = len(y)
sl = {s: i for i, s in enumerate(sorted({r['slide'] for r in R}))}; se = {s: i for i, s in enumerate(sorted({r['session_id'] for r in R}))}
a = np.array([sl[r['slide']] for r in R]); b = np.array([se[r['session_id']] for r in R]); lab = [r['diagnosis_label'] for r in R]
print('evaluations %d | slides %d | sessions %d | correct %d = %.1f%%' % (n, len(sl), len(se), y.sum(), 100 * y.mean()))
cnt = np.bincount(a); print('read once/twice/three times:', (cnt == 1).sum(), (cnt == 2).sum(), (cnt == 3).sum())
pairs = same = samec = 0
for s in np.where(cnt > 1)[0]:
    idx = np.where(a == s)[0]
    for i, j in itertools.combinations(idx, 2): pairs += 1; same += lab[i] == lab[j]; samec += y[i] == y[j]
print('slides read more than once: %d | reader pairs: %d | same diagnosis: %d | same right/wrong: %d' % ((cnt > 1).sum(), pairs, same, samec))
p = y.mean(); bread = n * p * (1 - p)
for name, g in (('session', b), ('slide', a)):
    meat = sum(((y - p)[g == k].sum()) ** 2 for k in np.unique(g)); s_ = np.sqrt(meat) / bread; G = len(np.unique(g))
    for adj, f in (('no small-sample correction', 1.0), ('G/(G-1) correction', np.sqrt(G / (G - 1)))):
        print('clustered by %-7s (%s): %.1f%% (%.1f-%.1f)' % (name, adj, 100 * p, 100 * expit(logit(p) - 1.96 * s_ * f), 100 * expit(logit(p) + 1.96 * s_ * f)))
A, B = len(sl), len(se); Z = np.zeros((n, A + B)); Z[np.arange(n), a] = 1; Z[np.arange(n), A + b] = 1
def inner(beta, s1, s2):
    d = np.r_[np.full(A, 1 / s1 ** 2), np.full(B, 1 / s2 ** 2)]; u = np.zeros(A + B)
    for _ in range(100):
        mu = expit(beta + Z @ u); g = Z.T @ (y - mu) - d * u; H = Z.T @ (Z * (mu * (1 - mu))[:, None]) + np.diag(d)
        step = np.linalg.solve(H, g); u = u + step
        if np.abs(step).max() < 1e-9: break
    mu = expit(beta + Z @ u); H = Z.T @ (Z * (mu * (1 - mu))[:, None]) + np.diag(d)
    ll = (y * np.log(mu) + (1 - y) * np.log(1 - mu)).sum() - 0.5 * (d * u * u).sum() + 0.5 * np.log(d).sum() - 0.5 * np.linalg.slogdet(H)[1]
    return ll
f = lambda t: -inner(t[0], np.exp(t[1]), np.exp(t[2]))
best = min((minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-7, maxiter=4000)) for x0 in ([0.6, 0.0, -1.0], [0.6, 0.5, -0.5], [0.6, -0.5, 0.0])), key=lambda r: r.fun)
print('mixed model (ML, Laplace): intercept %.2f | SD slide %.2f | SD session %.2f | log-lik %.2f' % (best.x[0], np.exp(best.x[1]), np.exp(best.x[2]), -best.fun))
for nm, t in (('no session effect', [best.x[0], best.x[1], -8]), ('no slide effect', [best.x[0], -8, best.x[2]])):
    r = minimize(lambda v: f([v[0], v[1] if nm == 'no session effect' else -8, -8 if nm == 'no session effect' else v[1]]), [best.x[0], 0.0], method='Nelder-Mead')
    print('  %s: log-lik %.2f' % (nm, -r.fun))
