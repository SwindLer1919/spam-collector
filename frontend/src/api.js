const BASE = import.meta.env.VITE_API_URL ?? "";

async function request(path, { method = "GET", body } = {}) {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => d.msg).join(", ")
      : data.detail;
    throw new Error(detail || `İstek başarısız (${res.status})`);
  }
  return data;
}

export const api = {
  health: () => request("/health"),
  classify: (text) => request("/api/v1/classify", { method: "POST", body: { text } }),
  classifyBatch: (messages) =>
    request("/api/v1/classify/batch", { method: "POST", body: { messages, store: true } }),
  messages: (params = {}) => {
    const qs = new URLSearchParams(
      Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ""),
    );
    return request(`/api/v1/messages?${qs}`);
  },
  report: (text, label) => request("/api/v1/messages", { method: "POST", body: { text, label } }),
  feedback: (id, label, category) =>
    request(`/api/v1/messages/${id}/feedback`, { method: "POST", body: { label, category } }),
  remove: (id) => request(`/api/v1/messages/${id}`, { method: "DELETE" }),
  stats: () => request("/api/v1/stats"),
  timeline: (weeks) => request(`/api/v1/stats/timeline?weeks=${weeks}`),
  importCsv: (content) => request("/api/v1/messages/import", { method: "POST", body: { content } }),
  exportUrl: `${BASE}/api/v1/messages/export`,
  sync: () => request("/api/v1/sync"),
  runSync: () => request("/api/v1/sync/run", { method: "POST" }),
  model: () => request("/api/v1/model"),
  retrain: () => request("/api/v1/model/retrain", { method: "POST" }),
  versions: () => request("/api/v1/model/versions"),
  activate: (version) =>
    request(`/api/v1/model/versions/${encodeURIComponent(version)}/activate`, { method: "POST" }),
};
