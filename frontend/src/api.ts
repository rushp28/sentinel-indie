import axios from "axios";
const api = axios.create({ baseURL: import.meta.env.VITE_API_BASE });

export async function batchHybrid(file: File) {
    const form = new FormData();
    form.append("file", file);
    const { data } = await api.post("/batch/hybrid", form, {
        headers: { "Content-Type": "multipart/form-data" },
    });
    return data as { n: number; items: any[] };
}

export type ResultRow = {
    player_id: string;
    p_engagement: number;
    p_sentiment: number;
    p_hybrid: number;
    predicted_label: number;
};

export async function getMetrics() {
    const res = await api.get("/metrics");
    return res.data as {
        sentiment: { roc_auc: number; pr_auc: number; f1: number };
        engagement: { roc_auc: number; pr_auc: number; f1: number };
        hybrid: { roc_auc: number; pr_auc: number; f1: number };
    };
}