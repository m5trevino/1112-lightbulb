// Real visitor counter: POST /api/visits adds one and returns the total, GET returns the total.
// Stored in this site's Netlify Blobs store. Uses compare-and-swap (onlyIfMatch / onlyIfNew)
// with retries so concurrent hits are not lost. No seed value: the count starts at 0.
import { getStore } from "@netlify/blobs";

const KEY = "visits-since-2026-11-28T13-30";  // restarted after deploy testing so test hits are not counted
const json = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });

export default async (req) => {
  const store = getStore({ name: "visitor-counter", consistency: "strong" });
  if (req.method === "GET") {
    const cur = await store.get(KEY, { type: "json" });
    return json({ count: cur?.count ?? 0 });
  }
  if (req.method !== "POST") return json({ error: "method not allowed" }, 405);
  for (let attempt = 0; attempt < 8; attempt++) {
    const entry = await store.getWithMetadata(KEY, { type: "json" });
    if (entry === null) {
      const { modified } = await store.setJSON(KEY, { count: 1 }, { onlyIfNew: true });
      if (modified) return json({ count: 1 });
    } else {
      const next = (entry.data?.count ?? 0) + 1;
      const { modified } = await store.setJSON(KEY, { count: next }, { onlyIfMatch: entry.etag });
      if (modified) return json({ count: next });
    }
    await new Promise((r) => setTimeout(r, 20 + Math.random() * 60));
  }
  return json({ error: "busy, try again" }, 503);
};

export const config = { path: "/api/visits" };
