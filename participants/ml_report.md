# ML Report — Operation Dead Drop

## Phase 3: Intel Classifier

### Dataset
- **Source:** `data/intel_history.csv` — 600 historical intel reports
- **Label:** `accurate` (1 = report was correct, 0 = wrong)
- **Features:** `claim` (MINE/CLEAR/FILE), `source` (SATELLITE/INFORMANT/SIGINT/DRONE), `age_hrs`, `corroborations`, `signal`

### Models Compared

| Model | CV AUC (5-fold) | Std |
|---|---|---|
| Logistic Regression | **0.8204** | ±0.025 |
| Gradient Boosting | 0.7701 | ±0.048 |

**Selected: Logistic Regression** (higher CV AUC, lower variance).

### Confusion Matrix (Training Set)

|  | Predicted Inaccurate | Predicted Accurate |
|---|---|---|
| **Actually Inaccurate** | 232 (TN) | 78 (FP) |
| **Actually Accurate** | 65 (FN) | 225 (TP) |

- **Precision:** 225 / (225+78) = 0.743
- **Recall:** 225 / (225+65) = 0.776
- **Train AUC:** 0.832

ROC curve saved to `models/roc_curve.png`.

### Cost-Based Thresholds

**Cost model:**
- Acting on wrong MINE or CLEAR intel: **−50 points** (stepping on mine or wasting path)
- Ignoring correct MINE or CLEAR intel: **−1 point** (minor detour)
- Acting on wrong FILE intel: **−5 points** (wasted steps)
- Ignoring correct FILE intel: **−1 point**

**Optimal thresholds derived from cost minimisation:**

| Claim Type | Threshold | Rationale |
|---|---|---|
| MINE | 0.95 | Very high — wrong action kills agent (−50) |
| CLEAR | 0.86 | High — stepping on a mine from wrong CLEAR is fatal |
| FILE | 0.84 | Lower acceptable — wrong file report costs only wasted steps |

> At threshold 0.95 for MINE/CLEAR, almost no intel is trusted as proof.
> Intel reports serve as **soft priors** only, never permissions to move.

---

## Phase 4: Signals

### DBSCAN Clustering (SIGINT Pings)

- **Input:** `sigint_pings.csv` — intercepted ping locations (x=col, y=row)
- **Algorithm:** DBSCAN (ε=1.5, min_samples=3)
- **Result:** Densest cluster centre used to build a 2D Gaussian prior over the grid
- **Purpose:** Most pings cluster near the file's true location; Gaussian spreads probability mass

### Log-Distance Regression (Listening Posts)

- **Input:** `ping_calibration.csv` (200 rows) + `listening_posts.csv` (5 posts per map)
- **Model:** `strength_dBm = a + b·log₁₀(distance) + c·foliage`
- **Fitted coefficients (practice data):**

| Coefficient | Value | Meaning |
|---|---|---|
| a (intercept) | −26.17 | Base signal |
| b (log-distance) | −59.15 | Attenuation with distance |
| c (foliage) | −12.26 | Foliage penalty |

- **R² = 0.883** — model explains 88.3% of signal variance
- **RMSE = 6.593 dBm**

For each listening post, distance to file is estimated by inverting the model:

$$\log_{10}(d) = \frac{\text{strength} - a - c \cdot \text{foliage}}{b}$$

A Gaussian ring (σ ≈ 0.5 × RMSE) around estimated distance creates a likelihood surface.

### Fused File Prior

```
file_prior = normalize(cluster_gaussian × regression_ring × intel_file_prior)
```

A small floor (1e-4) ensures no cell is zeroed by ML — only the KB may eliminate cells.

---

## Practice Map Results

| Map | Extracted | Alive | Actions Used | Actions Left |
|---|---|---|---|---|
| map_A | ✅ Yes | ✅ Yes | 73 | 27 |
| map_B | ✅ Yes | ✅ Yes | 73 | 27 |

Both maps solved within 30-second limit per map. No hard-coded coordinates used.
