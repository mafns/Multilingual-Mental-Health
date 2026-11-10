// Backend address. Set NEXT_PUBLIC_API_URL when the backend is not on localhost:8000,
// for example when opening the app from a phone on the same network.
export const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");
