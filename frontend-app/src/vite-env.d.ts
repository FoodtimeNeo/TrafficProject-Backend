/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Override yolobase origin (default: same origin). */
  readonly VITE_TRAFFIC_API_BASE_URL?: string
  /** Override sandbox control-plane origin (default: /sandbox-api in dev, http://127.0.0.1:8000 in prod). */
  readonly VITE_SANDBOX_API_BASE_URL?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
