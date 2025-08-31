import { useEffect, useMemo, useState } from "react";
import { batchHybrid, getMetrics } from "./api";
import type { ResultRow } from "./api";
import "./App.css";

type Metrics = { roc_auc: number; pr_auc: number; f1: number };

export default function App() {
    const [rows, setRows] = useState<ResultRow[]>([]);
    const [thr, setThr] = useState(0.69); // F1-tuned default
    const [busy, setBusy] = useState(false);
    const [err, setErr] = useState<string | null>(null);
    const [metrics, setMetrics] = useState<{ sentiment: Metrics; engagement: Metrics; hybrid: Metrics } | null>(null);

    useEffect(() => {
        getMetrics().then(setMetrics).catch(() => setMetrics(null));
    }, []);

    async function onFile(e: React.ChangeEvent<HTMLInputElement>) {
        const f = e.target.files?.[0];
        if (!f) return;
        setErr(null);
        setBusy(true);
        try {
            const res = await batchHybrid(f);
            setRows(res.items || []);
        } catch (e: any) {
            setErr(e?.response?.data?.detail || e.message || "Upload failed");
        } finally {
            setBusy(false);
        }
    }

    const labeled = useMemo(
        () => rows.map(r => ({ ...r, predicted_label: Number((r.p_hybrid ?? 0) >= thr) })),
        [rows, thr]
    );

    const totals = useMemo(() => {
        const churn = labeled.filter(r => r.predicted_label === 1).length;
        return { churn, keep: labeled.length - churn };
    }, [labeled]);

    function downloadCSV() {
        if (!labeled.length) return;
        const header = ["player_id","p_engagement","p_sentiment","p_hybrid","predicted_label","threshold"];
        const lines = [header.join(",")].concat(
            labeled.map(r => [r.player_id, r.p_engagement, r.p_sentiment, r.p_hybrid, r.predicted_label, thr].join(","))
        );
        const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url; a.download = "churn_predictions.csv"; a.click();
        URL.revokeObjectURL(url);
    }

    return (
        <div className="shell">
            <header className="header">
                <div className="brand">[ Indie Churn Assistant ]</div>
                <div className="sub">:: Predict churn with retro vibes ::</div>
            </header>

            <div className="layout">
                {/* Main Interactive Area */}
                <main>
                    {/* Controls */}
                    <div className="controls">
                        <div className="upload">
                            <label>
                                <input type="file" accept=".csv" onChange={onFile} disabled={busy} />
                                {busy ? "Uploading…" : "Upload CSV"}
                            </label>
                        </div>
                        <button className="btn btnPrimary" onClick={downloadCSV} disabled={!labeled.length}>Export CSV</button>
                        {err && <span className="error">{err}</span>}
                    </div>

                    {/* Threshold */}
                    <div className="sliderRow">
                        <div>Threshold: <b>{thr.toFixed(2)}</b></div>
                        <input className="slider" type="range" min={0} max={1} step={0.01}
                               value={thr} onChange={e => setThr(parseFloat(e.target.value))}/>
                        <div className="counts">Churn <b>{totals.churn}</b> • Keep <b>{totals.keep}</b></div>
                    </div>

                    {/* Results Table or Empty */}
                    {labeled.length === 0 ? (
                        <div className="tableWrap" style={{padding:"30px", textAlign:"center"}}>
                            <p style={{color:"var(--muted)"}}>No predictions yet. Upload a CSV to get started!</p>
                        </div>
                    ) : (
                        <div className="tableWrap">
                            <table className="table">
                                <thead>
                                <tr>
                                    <th>player_id</th>
                                    <th>p_engagement</th>
                                    <th>p_sentiment</th>
                                    <th>p_hybrid</th>
                                    <th>label</th>
                                </tr>
                                </thead>
                                <tbody>
                                {labeled.map((r, i) => (
                                    <tr key={i} style={{animationDelay:`${i*30}ms`}}>
                                        <td>{r.player_id}</td>
                                        <td>{r.p_engagement?.toFixed(3)}</td>
                                        <td>{r.p_sentiment?.toFixed(3)}</td>
                                        <td>{r.p_hybrid?.toFixed(3)}</td>
                                        <td>
                      <span className={`badge ${r.predicted_label ? "danger" : "ok"}`}>
                        {r.predicted_label ? "Churn" : "Keep"}
                      </span>
                                        </td>
                                    </tr>
                                ))}
                                </tbody>
                            </table>
                        </div>
                    )}
                </main>

                {/* Sidebar Stats Console */}
                <aside className="sidebar">
                    <div className="metricCard">
                        <h4>Hybrid Model</h4>
                        <div className="metricRow"><span>ROC-AUC</span><b>{(metrics?.hybrid?.roc_auc ?? 0).toFixed(3)}</b></div>
                        <div className="metricRow"><span>PR-AUC</span><b>{(metrics?.hybrid?.pr_auc ?? 0).toFixed(3)}</b></div>
                        <div className="metricRow"><span>F1</span><b>{(metrics?.hybrid?.f1 ?? 0).toFixed(3)}</b></div>
                    </div>
                    <div className="metricCard">
                        <h4>Engagement Model</h4>
                        <div className="metricRow"><span>ROC-AUC</span><b>{(metrics?.engagement?.roc_auc ?? 0).toFixed(3)}</b></div>
                        <div className="metricRow"><span>PR-AUC</span><b>{(metrics?.engagement?.pr_auc ?? 0).toFixed(3)}</b></div>
                        <div className="metricRow"><span>F1</span><b>{(metrics?.engagement?.f1 ?? 0).toFixed(3)}</b></div>
                    </div>
                    <div className="metricCard">
                        <h4>Sentiment Model</h4>
                        <div className="metricRow"><span>ROC-AUC</span><b>{(metrics?.sentiment?.roc_auc ?? 0).toFixed(3)}</b></div>
                        <div className="metricRow"><span>PR-AUC</span><b>{(metrics?.sentiment?.pr_auc ?? 0).toFixed(3)}</b></div>
                        <div className="metricRow"><span>F1</span><b>{(metrics?.sentiment?.f1 ?? 0).toFixed(3)}</b></div>
                    </div>
                </aside>
            </div>
        </div>
    );
}