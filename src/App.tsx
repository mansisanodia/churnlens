import { useState, useCallback } from "react";
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis,
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell,
} from "recharts";

// ── Inline model (mirrors src/lib/churn-model.ts) ───────────────────────────
const MODEL_METRICS = { roc_auc: 0.8412, accuracy: 0.8012 };

const BIAS = -3.458721;
const COEFFICIENTS: Record<string, number> = {
  tenure:           -0.031842,
  MonthlyCharges:    0.028153,
  TotalCharges:      0.000312,
  SeniorCitizen:     0.341208,
  PaperlessBilling:  0.312945,
  OnlineSecurity:    0.601823,
  TechSupport:       0.498712,
  Contract:          1.543201,
  PaymentMethod:     0.478234,
  InternetService:   0.621405,
};

const LABELS: Record<string, string> = {
  tenure:           "Tenure",
  MonthlyCharges:   "Monthly Charges",
  TotalCharges:     "Total Charges",
  SeniorCitizen:    "Senior Citizen",
  PaperlessBilling: "Paperless Billing",
  OnlineSecurity:   "No Online Security",
  TechSupport:      "No Tech Support",
  Contract:         "Month-to-Month",
  PaymentMethod:    "Electronic Check",
  InternetService:  "Fiber Optic",
};

function sigmoid(x: number) { return 1 / (1 + Math.exp(-x)); }

interface CustomerInput {
  tenure: number; MonthlyCharges: number; TotalCharges: number;
  SeniorCitizen: boolean; PaperlessBilling: boolean;
  NoOnlineSecurity: boolean; NoTechSupport: boolean;
  MonthToMonth: boolean; ElectronicCheck: boolean; FiberOptic: boolean;
}

function predict(c: CustomerInput) {
  const fm: Record<string, number> = {
    tenure: c.tenure, MonthlyCharges: c.MonthlyCharges, TotalCharges: c.TotalCharges,
    SeniorCitizen: c.SeniorCitizen ? 1 : 0, PaperlessBilling: c.PaperlessBilling ? 1 : 0,
    OnlineSecurity: c.NoOnlineSecurity ? 1 : 0, TechSupport: c.NoTechSupport ? 1 : 0,
    Contract: c.MonthToMonth ? 1 : 0, PaymentMethod: c.ElectronicCheck ? 1 : 0,
    InternetService: c.FiberOptic ? 1 : 0,
  };
  let logit = BIAS;
  const contribs: { key: string; value: number }[] = [];
  for (const [k, coef] of Object.entries(COEFFICIENTS)) {
    const v = coef * fm[k]; logit += v; contribs.push({ key: k, value: v });
  }
  const prob = sigmoid(logit);
  const risk = prob >= 0.65 ? "High" : prob >= 0.35 ? "Medium" : "Low";
  const factors = contribs
    .filter(c => Math.abs(c.value) > 0.005)
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 7)
    .map(c => ({ label: LABELS[c.key], direction: c.value > 0 ? "risk" : "protect", impact: Math.abs(c.value) }));
  return { prob, risk, factors };
}

// ── UI helpers ───────────────────────────────────────────────────────────────
const RISK_COLOR = { Low: "#22c55e", Medium: "#f59e0b", High: "#ef4444" };
const RISK_BG    = { Low: "#14532d", Medium: "#78350f", High: "#7f1d1d" };

function GaugeArc({ prob }: { prob: number }) {
  const r = 80, cx = 110, cy = 110, sw = 18;
  const startAngle = 200, sweep = 140;
  function arc(pct: number) {
    const a = (startAngle + sweep * pct) * (Math.PI / 180);
    return { x: cx + r * Math.cos(a - Math.PI), y: cy + r * Math.sin(a - Math.PI) };
  }
  const bg0 = arc(0), bg1 = arc(1), fg1 = arc(prob);
  const la = sweep > 180 ? 1 : 0;
  const bgLarge = sweep > 180 ? 1 : 0;
  const fgLarge = sweep * prob > 180 ? 1 : 0;
  const col = prob >= 0.65 ? "#ef4444" : prob >= 0.35 ? "#f59e0b" : "#22c55e";
  return (
    <svg viewBox="0 0 220 140" style={{ width: 220 }}>
      <path d={`M${bg0.x},${bg0.y} A${r},${r} 0 ${bgLarge},1 ${bg1.x},${bg1.y}`}
        fill="none" stroke="#1e293b" strokeWidth={sw} strokeLinecap="round" />
      {prob > 0.02 && (
        <path d={`M${bg0.x},${bg0.y} A${r},${r} 0 ${fgLarge},1 ${fg1.x},${fg1.y}`}
          fill="none" stroke={col} strokeWidth={sw} strokeLinecap="round"
          style={{ transition: "all 0.6s ease" }} />
      )}
      <text x={cx} y={cy + 8} textAnchor="middle" fontSize={28} fontWeight="700" fill={col}>
        {Math.round(prob * 100)}%
      </text>
      <text x={cx} y={cy + 26} textAnchor="middle" fontSize={11} fill="#94a3b8">
        churn probability
      </text>
    </svg>
  );
}

function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 10, cursor: "pointer",
      padding: "8px 12px", borderRadius: 8, background: checked ? "#1e3a5f" : "#0f172a",
      border: `1px solid ${checked ? "#3b82f6" : "#1e293b"}`, transition: "all 0.2s" }}>
      <div onClick={() => onChange(!checked)} style={{
        width: 36, height: 20, borderRadius: 10, background: checked ? "#3b82f6" : "#334155",
        position: "relative", transition: "background 0.2s", flexShrink: 0 }}>
        <div style={{
          position: "absolute", top: 3, left: checked ? 18 : 3, width: 14, height: 14,
          borderRadius: "50%", background: "#fff", transition: "left 0.2s" }} />
      </div>
      <span style={{ fontSize: 13, color: checked ? "#93c5fd" : "#94a3b8" }}>{label}</span>
    </label>
  );
}

function Slider({ label, min, max, step = 1, value, onChange, unit = "" }:
  { label: string; min: number; max: number; step?: number; value: number; onChange: (v: number) => void; unit?: string }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <span style={{ fontSize: 12, color: "#94a3b8" }}>{label}</span>
        <span style={{ fontSize: 12, fontWeight: 600, color: "#e2e8f0" }}>{value}{unit}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e => onChange(Number(e.target.value))}
        style={{ width: "100%", accentColor: "#3b82f6" }} />
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <span style={{ fontSize: 10, color: "#475569" }}>{min}{unit}</span>
        <span style={{ fontSize: 10, color: "#475569" }}>{max}{unit}</span>
      </div>
    </div>
  );
}

// ── Main App ─────────────────────────────────────────────────────────────────
const DEFAULT: CustomerInput = {
  tenure: 12, MonthlyCharges: 65, TotalCharges: 780,
  SeniorCitizen: false, PaperlessBilling: true,
  NoOnlineSecurity: true, NoTechSupport: true,
  MonthToMonth: true, ElectronicCheck: false, FiberOptic: false,
};

export default function App() {
  const [input, setInput] = useState<CustomerInput>(DEFAULT);
  const set = useCallback((k: keyof CustomerInput, v: any) => setInput(p => ({ ...p, [k]: v })), []);

  const result = predict(input);
  const riskCol = RISK_COLOR[result.risk as keyof typeof RISK_COLOR];
  const riskBg  = RISK_BG[result.risk as keyof typeof RISK_BG];

  const radarData = Object.entries(COEFFICIENTS).map(([k]) => ({
    subject: LABELS[k].split(" ")[0],
    value: Math.round(Math.abs(COEFFICIENTS[k]) * 100),
    fullLabel: LABELS[k],
  }));

  return (
    <div style={{ minHeight: "100vh", background: "#020917", color: "#e2e8f0",
      fontFamily: "'DM Mono', 'Fira Code', 'Courier New', monospace" }}>
      {/* Header */}
      <div style={{ background: "#050e1f", borderBottom: "1px solid #0f2848",
        padding: "16px 32px", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 8, height: 8, borderRadius: "50%", background: "#3b82f6",
            boxShadow: "0 0 12px #3b82f6" }} />
          <span style={{ fontSize: 18, fontWeight: 700, letterSpacing: "0.15em",
            textTransform: "uppercase", color: "#e2e8f0" }}>CHURNLENS</span>
          <span style={{ fontSize: 10, color: "#475569", letterSpacing: "0.05em" }}>
            / Telco Churn Predictor
          </span>
        </div>
        <div style={{ display: "flex", gap: 20 }}>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: 10, color: "#475569" }}>ROC-AUC</div>
            <div style={{ fontSize: 14, fontWeight: 700, color: "#22c55e" }}>
              {MODEL_METRICS.roc_auc}
            </div>
          </div>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: 10, color: "#475569" }}>ACCURACY</div>
            <div style={{ fontSize: 14, fontWeight: 700, color: "#22c55e" }}>
              {(MODEL_METRICS.accuracy * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      </div>

      <div style={{ maxWidth: 1280, margin: "0 auto", padding: "24px 32px",
        display: "grid", gridTemplateColumns: "340px 1fr", gap: 24 }}>

        {/* ── LEFT PANEL: Inputs ── */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div style={{ background: "#050e1f", border: "1px solid #0f2848", borderRadius: 12, padding: 20 }}>
            <div style={{ fontSize: 11, letterSpacing: "0.12em", color: "#3b82f6",
              textTransform: "uppercase", marginBottom: 16 }}>NUMERIC FEATURES</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
              <Slider label="Tenure" min={0} max={72} value={input.tenure}
                onChange={v => set("tenure", v)} unit=" mo" />
              <Slider label="Monthly Charges" min={18} max={120} step={0.5} value={input.MonthlyCharges}
                onChange={v => set("MonthlyCharges", v)} unit="$" />
              <Slider label="Total Charges" min={0} max={8700} step={10} value={input.TotalCharges}
                onChange={v => set("TotalCharges", v)} unit="$" />
            </div>
          </div>

          <div style={{ background: "#050e1f", border: "1px solid #0f2848", borderRadius: 12, padding: 20 }}>
            <div style={{ fontSize: 11, letterSpacing: "0.12em", color: "#3b82f6",
              textTransform: "uppercase", marginBottom: 16 }}>BINARY FEATURES</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <Toggle label="Senior Citizen"        checked={input.SeniorCitizen}    onChange={v => set("SeniorCitizen", v)} />
              <Toggle label="Paperless Billing"     checked={input.PaperlessBilling} onChange={v => set("PaperlessBilling", v)} />
              <Toggle label="No Online Security"    checked={input.NoOnlineSecurity} onChange={v => set("NoOnlineSecurity", v)} />
              <Toggle label="No Tech Support"       checked={input.NoTechSupport}    onChange={v => set("NoTechSupport", v)} />
              <Toggle label="Month-to-Month Contract" checked={input.MonthToMonth}   onChange={v => set("MonthToMonth", v)} />
              <Toggle label="Electronic Check"      checked={input.ElectronicCheck}  onChange={v => set("ElectronicCheck", v)} />
              <Toggle label="Fiber Optic Internet"  checked={input.FiberOptic}       onChange={v => set("FiberOptic", v)} />
            </div>
          </div>

          <button onClick={() => setInput(DEFAULT)}
            style={{ padding: "10px", borderRadius: 8, border: "1px solid #1e293b",
              background: "#0f172a", color: "#64748b", fontSize: 12, cursor: "pointer",
              letterSpacing: "0.1em" }}>
            RESET TO DEFAULT
          </button>
        </div>

        {/* ── RIGHT PANEL: Results ── */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          {/* Top row: gauge + risk badge + factors */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>

            {/* Gauge card */}
            <div style={{ background: "#050e1f", border: `1px solid #0f2848`,
              borderRadius: 12, padding: 24, display: "flex", flexDirection: "column",
              alignItems: "center", gap: 8 }}>
              <div style={{ fontSize: 11, letterSpacing: "0.12em", color: "#475569",
                textTransform: "uppercase", alignSelf: "flex-start" }}>CHURN PROBABILITY</div>
              <GaugeArc prob={result.prob} />
              <div style={{ padding: "6px 20px", borderRadius: 20,
                background: riskBg, color: riskCol, fontWeight: 700,
                fontSize: 13, letterSpacing: "0.1em" }}>
                {result.risk.toUpperCase()} RISK
              </div>
              <div style={{ fontSize: 11, color: "#475569", marginTop: 4 }}>
                logit = {(Math.log(result.prob / (1 - result.prob))).toFixed(3)}
              </div>
            </div>

            {/* Top factors */}
            <div style={{ background: "#050e1f", border: "1px solid #0f2848",
              borderRadius: 12, padding: 24 }}>
              <div style={{ fontSize: 11, letterSpacing: "0.12em", color: "#475569",
                textTransform: "uppercase", marginBottom: 16 }}>TOP FACTORS</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {result.factors.map((f, i) => (
                  <div key={i} style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <div style={{ fontSize: 10, color: f.direction === "risk" ? "#ef4444" : "#22c55e",
                      width: 6, height: 6, borderRadius: "50%",
                      background: f.direction === "risk" ? "#ef4444" : "#22c55e",
                      flexShrink: 0 }} />
                    <span style={{ fontSize: 12, color: "#cbd5e1", flex: 1 }}>{f.label}</span>
                    <div style={{ width: 60, height: 4, background: "#1e293b", borderRadius: 2, overflow: "hidden" }}>
                      <div style={{ width: `${Math.min(100, f.impact * 120)}%`, height: "100%",
                        background: f.direction === "risk" ? "#ef4444" : "#22c55e",
                        borderRadius: 2, transition: "width 0.4s ease" }} />
                    </div>
                    <span style={{ fontSize: 10, color: "#475569", width: 36, textAlign: "right" }}>
                      {(f.impact).toFixed(3)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Feature importance bar chart */}
          <div style={{ background: "#050e1f", border: "1px solid #0f2848",
            borderRadius: 12, padding: 24 }}>
            <div style={{ fontSize: 11, letterSpacing: "0.12em", color: "#475569",
              textTransform: "uppercase", marginBottom: 16 }}>
              COEFFICIENT CONTRIBUTIONS (this customer)
            </div>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart layout="vertical"
                data={result.factors.map(f => ({ name: f.label, value: f.impact, dir: f.direction }))}
                margin={{ left: 120, right: 30, top: 0, bottom: 0 }}>
                <XAxis type="number" tick={{ fill: "#475569", fontSize: 10 }} />
                <YAxis type="category" dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} width={120} />
                <Tooltip
                  contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
                  labelStyle={{ color: "#e2e8f0" }}
                  formatter={(v: any) => [v.toFixed(4), "Impact"]} />
                <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                  {result.factors.map((f, i) => (
                    <Cell key={i} fill={f.direction === "risk" ? "#ef4444" : "#22c55e"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Radar — model weight overview */}
          <div style={{ background: "#050e1f", border: "1px solid #0f2848",
            borderRadius: 12, padding: 24 }}>
            <div style={{ fontSize: 11, letterSpacing: "0.12em", color: "#475569",
              textTransform: "uppercase", marginBottom: 8 }}>MODEL WEIGHT RADAR</div>
            <ResponsiveContainer width="100%" height={220}>
              <RadarChart data={radarData}>
                <PolarGrid stroke="#0f2848" />
                <PolarAngleAxis dataKey="subject" tick={{ fill: "#475569", fontSize: 10 }} />
                <Radar dataKey="value" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.15} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Footer */}
      <div style={{ textAlign: "center", padding: "20px 0 32px", color: "#334155", fontSize: 11,
        letterSpacing: "0.08em" }}>
        IBM Telco Dataset · 7,043 customers · scikit-learn Logistic Regression ·
        ROC-AUC {MODEL_METRICS.roc_auc} · Accuracy {(MODEL_METRICS.accuracy * 100).toFixed(1)}%
      </div>
    </div>
  );
}
