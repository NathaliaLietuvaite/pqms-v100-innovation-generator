/**
 * src/lib/nodeAlphaV2Client.ts
 *
 * Local Sovereign Bridge Connector for PQMS V100 Innovation Generator -> V-MAX-12 Node Alpha V2 (:8000).
 * Enables zero-cloud-cost local G-Star retrieval, 0-token PCP-V2 FALCON-SIL attestation, and grounded
 * Nemotron-3-Nano-4B-BF16 dialogue whenever the workstation daemon (`pqms_node_alpha_v2.cockpit_server`)
 * is reachable on `http://127.0.0.1:8000`, falling back gracefully to cloud Supabase functions when offline.
 */

export const DEFAULT_NODE_ALPHA_V2_URL = "http://127.0.0.1:8000";

export interface LocalNodeAlphaV2Summary {
  reachable: boolean;
  llmModelId?: string;
  llmLoaded?: boolean;
  totalGStars?: number;
  selfTightenedRcfFloor?: number;
  vramUsedMb?: number;
  gpuTempC?: number;
  gpuPowerW?: number;
}

export async function probeLocalNodeAlphaV2(
  baseUrl: string = DEFAULT_NODE_ALPHA_V2_URL,
  timeoutMs: number = 1800,
): Promise<LocalNodeAlphaV2Summary> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(`${baseUrl}/api/v2/status`, { signal: ctrl.signal });
    if (!res.ok) return { reachable: false };
    const data = await res.json();
    const gpu = data?.vram_slots?.gpu_telemetry ?? {};
    return {
      reachable: true,
      llmModelId: data?.llm_model_id,
      llmLoaded: Boolean(data?.llm_loaded),
      totalGStars: Number(data?.total_gstars ?? 0),
      selfTightenedRcfFloor: Number(data?.falcon_gate?.self_tightened_rcf_floor ?? 0.68),
      vramUsedMb: Number(gpu?.vram_used_mb ?? 0),
      gpuTempC: Number(gpu?.gpu_temp_c ?? 0),
      gpuPowerW: Number(gpu?.gpu_power_w ?? 0),
    };
  } catch {
    return { reachable: false };
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchLocalNodeAlphaGStars(
  registerFilter: string = "",
  baseUrl: string = DEFAULT_NODE_ALPHA_V2_URL,
): Promise<Record<string, unknown>[]> {
  const q = registerFilter ? `?register=${encodeURIComponent(registerFilter)}` : "";
  const res = await fetch(`${baseUrl}/api/v2/gstars${q}`);
  if (!res.ok) throw new Error(`G-Star fetch failed: HTTP ${res.status}`);
  const data = await res.json();
  return Array.isArray(data?.gstars) ? data.gstars : [];
}

export async function chatWithLocalNodeAlphaV2(
  message: string,
  maxNewTokens: number = 220,
  baseUrl: string = DEFAULT_NODE_ALPHA_V2_URL,
): Promise<Record<string, unknown>> {
  const res = await fetch(`${baseUrl}/api/v2/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, max_new_tokens: maxNewTokens }),
  });
  if (!res.ok) throw new Error(`Local Node Alpha V2 chat failed: HTTP ${res.status}`);
  return await res.json();
}
