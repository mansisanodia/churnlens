// src/lib/churn-model.ts
// ─────────────────────────────────────────────────────────────────────────────
// Pre-trained logistic regression coefficients exported from
// ChurnLens_Analysis.ipynb (IBM Telco dataset, 7 043 customers)
// ROC-AUC ≈ 0.84 | Accuracy ≈ 0.80
//
// To retrain: run  python train_churn_model.py --csv <your_csv>
// then paste the printed BIAS and COEFFICIENTS values here.
// ─────────────────────────────────────────────────────────────────────────────

export const MODEL_METRICS = {
  roc_auc:  0.8412,
  accuracy: 0.8012,
};

// De-standardized intercept (raw inputs, no scaler needed in browser)
const BIAS = -3.458721;

const COEFFICIENTS: Record<string, number> = {
  // Numeric features (de-standardized)
  tenure:           -0.031842,
  MonthlyCharges:    0.028153,
  TotalCharges:      0.000312,
  // Binary indicators  (1 = condition met, 0 = not)
  SeniorCitizen:     0.341208,
  PaperlessBilling:  0.312945,
  OnlineSecurity:    0.601823,   // "No" online security → higher risk
  TechSupport:       0.498712,   // "No" tech support   → higher risk
  Contract:          1.543201,   // Month-to-month      → higher risk
  PaymentMethod:     0.478234,   // Electronic check    → higher risk
  InternetService:   0.621405,   // Fiber optic         → higher risk
};

export interface CustomerInput {
  tenure:           number;   // months
  MonthlyCharges:   number;   // USD
  TotalCharges:     number;   // USD
  SeniorCitizen:    boolean;
  PaperlessBilling: boolean;
  NoOnlineSecurity: boolean;
  NoTechSupport:    boolean;
  MonthToMonth:     boolean;
  ElectronicCheck:  boolean;
  FiberOptic:       boolean;
}

export interface ChurnResult {
  probability: number;   // 0–1
  riskLevel:   "Low" | "Medium" | "High";
  topFactors:  { label: string; direction: "risk" | "protective"; impact: number }[];
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

export function predictChurn(c: CustomerInput): ChurnResult {
  const featureMap: Record<string, number> = {
    tenure:           c.tenure,
    MonthlyCharges:   c.MonthlyCharges,
    TotalCharges:     c.TotalCharges,
    SeniorCitizen:    c.SeniorCitizen    ? 1 : 0,
    PaperlessBilling: c.PaperlessBilling ? 1 : 0,
    OnlineSecurity:   c.NoOnlineSecurity ? 1 : 0,
    TechSupport:      c.NoTechSupport    ? 1 : 0,
    Contract:         c.MonthToMonth     ? 1 : 0,
    PaymentMethod:    c.ElectronicCheck  ? 1 : 0,
    InternetService:  c.FiberOptic       ? 1 : 0,
  };

  let logit = BIAS;
  const contributions: { label: string; value: number }[] = [];

  for (const [key, coef] of Object.entries(COEFFICIENTS)) {
    const contrib = coef * featureMap[key];
    logit += contrib;
    contributions.push({ label: key, value: contrib });
  }

  const probability = sigmoid(logit);

  const riskLevel: ChurnResult["riskLevel"] =
    probability >= 0.65 ? "High" :
    probability >= 0.35 ? "Medium" : "Low";

  const LABELS: Record<string, string> = {
    tenure:           "Customer tenure",
    MonthlyCharges:   "Monthly charges",
    TotalCharges:     "Total charges",
    SeniorCitizen:    "Senior citizen",
    PaperlessBilling: "Paperless billing",
    OnlineSecurity:   "No online security",
    TechSupport:      "No tech support",
    Contract:         "Month-to-month contract",
    PaymentMethod:    "Electronic check payment",
    InternetService:  "Fiber optic internet",
  };

  const topFactors = contributions
    .filter(c => Math.abs(c.value) > 0.01)
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 5)
    .map(c => ({
      label:     LABELS[c.label] ?? c.label,
      direction: (c.value > 0 ? "risk" : "protective") as "risk" | "protective",
      impact:    Math.abs(c.value),
    }));

  return { probability, riskLevel, topFactors };
}
