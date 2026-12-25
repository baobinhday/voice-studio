// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import type { DictKey, Locale } from "../../app/i18n";

export type CodeLang = "javascript" | "python" | "curl" | "rust";

export interface DocContext {
  baseUrl: string;
  apiKey: string;
  includeAuthHeader: boolean;
  ttsModel: string;
  sttModel: string;
}

export interface ApiParamDoc {
  name: string;
  type: string;
  required?: boolean;
  descEn: string;
  descVi: string;
}

export interface ApiEndpointDoc {
  id: string;
  method: "GET" | "POST" | "PUT" | "DELETE";
  path: string;
  titleEn: string;
  titleVi: string;
  descEn: string;
  descVi: string;
  openaiSupported?: boolean;
  params?: ApiParamDoc[];
  buildSnippet: (lang: CodeLang, ctx: DocContext) => string;
}

export interface ApiGroupDoc {
  id: "tts" | "stt" | "voices" | "models" | "production" | "system";
  titleKey: DictKey;
  descEn: string;
  descVi: string;
  endpoints: ApiEndpointDoc[];
}

export interface McpToolDoc {
  name: string;
  params: string;
  descEn: string;
  descVi: string;
}

function authHeaderCurl(ctx: DocContext): string {
  return ctx.includeAuthHeader ? ` \\\n  -H "Authorization: Bearer ${ctx.apiKey}"` : "";
}

function authHeaderJs(ctx: DocContext): string {
  return ctx.includeAuthHeader ? `"Authorization": "Bearer ${ctx.apiKey}", ` : "";
}

function indentBlock(text: string, spaces: number): string {
  const pad = " ".repeat(spaces);
  return text
    .split("\n")
    .map((line) => (line ? `${pad}${line}` : line))
    .join("\n");
}

function pythonValue(val: unknown, indent = 4): string {
  if (val === null) return "None";
  if (typeof val === "boolean") return val ? "True" : "False";
  if (typeof val === "number") return String(val);
  if (typeof val === "string") return JSON.stringify(val);
  const pad = " ".repeat(indent);
  const closePad = " ".repeat(Math.max(0, indent - 4));
  if (Array.isArray(val)) {
    if (val.length === 0) return "[]";
    const items = val.map((item) => `${pad}${pythonValue(item, indent + 4)}`).join(",\n");
    return `[\n${items},\n${closePad}]`;
  }
  if (typeof val === "object") {
    const entries = Object.entries(val as Record<string, unknown>);
    if (entries.length === 0) return "{}";
    const lines = entries
      .map(([k, v]) => `${pad}${JSON.stringify(k)}: ${pythonValue(v, indent + 4)}`)
      .join(",\n");
    return `{\n${lines},\n${closePad}}`;
  }
  return JSON.stringify(val);
}

function jsonRequestSnippet(
  lang: CodeLang,
  ctx: DocContext,
  method: "GET" | "POST" | "PUT",
  path: string,
  body?: Record<string, unknown>,
  binaryOut?: string,
): string {
  const url = `${ctx.baseUrl}${path}`;
  const jsonBody = body ? JSON.stringify(body, null, 2) : "";

  if (lang === "curl") {
    const auth = authHeaderCurl(ctx);
    const outFlag = binaryOut ? ` \\\n  --output ${binaryOut}` : "";
    if (method === "GET") {
      return `curl -sS "${url}"${auth}${outFlag}`;
    }
    return `curl -sS -X ${method} "${url}"${auth} \\\n  -H "Content-Type: application/json" \\\n  -d '${jsonBody}'${outFlag}`;
  }

  if (lang === "python") {
    const headersLine = ctx.includeAuthHeader
      ? `headers = {"Authorization": "Bearer ${ctx.apiKey}"}\n`
      : "";
    const headersArg = ctx.includeAuthHeader ? ", headers=headers" : "";
    const pyBody = body ? `payload = ${pythonValue(body)}\n` : "";
    const jsonArg = body ? ", json=payload" : "";
    const callFn = `requests.${method.toLowerCase()}`;
    const tail = binaryOut
      ? `with open("${binaryOut}", "wb") as f:\n    f.write(res.content)`
      : `print(res.json())`;

    return `import requests

${headersLine}${pyBody}res = ${callFn}("${url}"${jsonArg}${headersArg})
res.raise_for_status()
${tail}`;
  }

  if (lang === "rust") {
    const bearerChain = ctx.includeAuthHeader
      ? `\n    .bearer_auth("${ctx.apiKey}")`
      : "";
    const jsonMacro = body ? `serde_json::json!(${indentBlock(jsonBody, 4).trimStart()})` : "";
    const jsonChain = body ? `\n    .json(&${jsonMacro})` : "";
    const reqCall = method.toLowerCase();
    const tail = binaryOut
      ? `let bytes = res.bytes().await?;\nstd::fs::write("${binaryOut}", &bytes)?;`
      : `println!("{}", res.text().await?);`;

    return `use reqwest::Client;

let client = Client::new();
let res = client
    .${reqCall}("${url}")${bearerChain}${jsonChain}
    .send()
    .await?
    .error_for_status()?;
${tail}`;
  }

  // javascript
  if (method === "GET") {
    const headersBlock = ctx.includeAuthHeader
      ? `, {\n  headers: { "Authorization": "Bearer ${ctx.apiKey}" },\n}`
      : "";
    if (binaryOut) {
      return `import fs from "node:fs/promises";

const res = await fetch("${url}"${headersBlock});
if (!res.ok) throw new Error(\`HTTP \${res.status}: \${await res.text()}\`);
await fs.writeFile("${binaryOut}", Buffer.from(await res.arrayBuffer()));`;
    }
    return `const res = await fetch("${url}"${headersBlock});
if (!res.ok) throw new Error(\`HTTP \${res.status}: \${await res.text()}\`);
const data = await res.json();
console.log(data);`;
  }

  const headersObj = `{ ${authHeaderJs(ctx)}"Content-Type": "application/json" }`;
  if (binaryOut) {
    return `import fs from "node:fs/promises";

const res = await fetch("${url}", {
  method: "${method}",
  headers: ${headersObj},
  body: JSON.stringify(${jsonBody}),
});
if (!res.ok) throw new Error(\`HTTP \${res.status}: \${await res.text()}\`);
await fs.writeFile("${binaryOut}", Buffer.from(await res.arrayBuffer()));`;
  }

  return `const res = await fetch("${url}", {
  method: "${method}",
  headers: ${headersObj},
  body: JSON.stringify(${jsonBody}),
});
if (!res.ok) throw new Error(\`HTTP \${res.status}: \${await res.text()}\`);
const data = await res.json();
console.log(data);`;
}

function multipartSnippet(
  lang: CodeLang,
  ctx: DocContext,
  path: string,
  fileField: string,
  fileName: string,
  fields: Array<[string, string]>,
): string {
  const url = `${ctx.baseUrl}${path}`;

  if (lang === "curl") {
    const fieldLines = fields.map(([k, v]) => ` \\\n  -F "${k}=${v}"`).join("");
    return `curl -sS -X POST "${url}"${authHeaderCurl(ctx)} \\\n  -F "${fileField}=@${fileName}"${fieldLines}`;
  }

  if (lang === "python") {
    const headersLine = ctx.includeAuthHeader
      ? `headers = {"Authorization": "Bearer ${ctx.apiKey}"}\n`
      : "";
    const headersArg = ctx.includeAuthHeader ? ", headers=headers" : "";
    const dataPairs = fields.map(([k, v]) => `    "${k}": ${JSON.stringify(v)},`).join("\n");
    const dataBlock = fields.length > 0 ? `data = {\n${dataPairs}\n}\n` : "";
    const dataArg = fields.length > 0 ? ", data=data" : "";
    return `import requests

${headersLine}${dataBlock}with open("${fileName}", "rb") as f:
    res = requests.post("${url}", files={"${fileField}": f}${dataArg}${headersArg})
res.raise_for_status()
print(res.json())`;
  }

  if (lang === "rust") {
    const bearerChain = ctx.includeAuthHeader
      ? `\n    .bearer_auth("${ctx.apiKey}")`
      : "";
    const textChains = fields
      .map(([k, v]) => `\n    .text("${k}", ${JSON.stringify(v)})`)
      .join("");
    return `use reqwest::{Client, multipart};

let form = multipart::Form::new()
    .file("${fileField}", "${fileName}")
    .await?${textChains};

let res = Client::new()
    .post("${url}")${bearerChain}
    .multipart(form)
    .send()
    .await?
    .error_for_status()?;
println!("{}", res.text().await?);`;
  }

  // javascript
  const appendLines = fields
    .map(([k, v]) => `\nform.append("${k}", ${JSON.stringify(v)});`)
    .join("");
  const headersPart = ctx.includeAuthHeader
    ? `,\n  headers: { "Authorization": "Bearer ${ctx.apiKey}" }`
    : "";
  return `import fs from "node:fs/promises";

const form = new FormData();
const bytes = await fs.readFile("${fileName}");
form.append("${fileField}", new Blob([bytes]), "${fileName}");${appendLines}

const res = await fetch("${url}", {
  method: "POST",
  body: form${headersPart},
});
if (!res.ok) throw new Error(\`HTTP \${res.status}: \${await res.text()}\`);
console.log(await res.json());`;
}

export const API_GROUPS: ApiGroupDoc[] = [
  {
    id: "tts",
    titleKey: "apiGroupTts",
    descEn: "OpenAI-compatible audio synthesis and native Voice Studio TTS generation.",
    descVi: "Tạo giọng nói chuẩn OpenAI và API native kèm điều chỉnh tốc độ, giọng mẫu & lịch sử.",
    endpoints: [
      {
        id: "openai-speech",
        method: "POST",
        path: "/v1/audio/speech",
        titleEn: "OpenAI Text-to-Speech",
        titleVi: "Tạo giọng nói (/v1/audio/speech)",
        descEn: "Drop-in replacement for /v1/audio/speech returning mp3, wav, opus, aac, flac, or pcm.",
        descVi: "Tương thích trực tiếp chuẩn /v1/audio/speech, trả về file âm thanh mp3, wav, opus, aac, flac hoặc pcm.",
        openaiSupported: true,
        params: [
          { name: "model", type: "string", descEn: "HF repo ID or installed model UUID", descVi: "Repo HF hoặc UUID model" },
          { name: "input", type: "string", required: true, descEn: "Text to speak", descVi: "Nội dung văn bản cần đọc" },
          { name: "voice", type: "string", descEn: "Voice ID, name, or preset:<id>", descVi: "Voice ID, tên giọng hoặc preset:<id>" },
          { name: "response_format", type: "string", descEn: "mp3 (default), wav, flac, opus, aac, pcm", descVi: "mp3 (mặc định), wav, flac, opus, aac, pcm" },
          { name: "speed", type: "number", descEn: "0.5 to 2.0 (default 1.0)", descVi: "0.5 đến 2.0 (mặc định 1.0)" },
          { name: "stream", type: "boolean", descEn: "Send wav or pcm audio while it is generated (default false). Can be turned off in Settings", descVi: "Gửi dần âm thanh wav hoặc pcm trong lúc tạo (mặc định false). Có thể tắt trong Cài đặt" },
        ],
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(
            lang,
            ctx,
            "POST",
            "/v1/audio/speech",
            {
              model: ctx.ttsModel,
              input: "Xin chào! Đây là Voice Studio.",
              voice: "default",
              response_format: "mp3",
              speed: 1.0,
            },
            "speech.mp3",
          ),
      },
      {
        id: "openai-voices",
        method: "GET",
        path: "/v1/audio/voices",
        titleEn: "List Usable Voices (OpenAI)",
        titleVi: "Danh sách giọng khả dụng (/v1/audio/voices)",
        descEn: "Lists both cloned voice profiles and built-in preset voices of installed TTS models.",
        descVi: "Trả về toàn bộ giọng clone lẫn giọng mẫu có sẵn của các TTS model đang cài đặt.",
        openaiSupported: true,
        params: [
          { name: "model", type: "string", descEn: "Optional model UUID or HF repo filter", descVi: "Tùy chọn lọc theo UUID hoặc HF repo" },
        ],
        buildSnippet: (lang, ctx) => jsonRequestSnippet(lang, ctx, "GET", "/v1/audio/voices"),
      },
      {
        id: "native-tts-generate",
        method: "POST",
        path: "/api/v1/tts/generate",
        titleEn: "Generate Speech (Native)",
        titleVi: "Tạo giọng nói (Native JSON)",
        descEn: "Queues TTS synthesis, records generation history, and returns audio_url + duration metadata.",
        descVi: "Tạo giọng đọc, tự lưu lịch sử và trả về audio_url, sample_rate cùng thời lượng.",
        params: [
          { name: "model_id", type: "string", required: true, descEn: "Model UUID or HF repo ID", descVi: "UUID hoặc HF repo ID" },
          { name: "text", type: "string", required: true, descEn: "Input text (supports [pause Xs] and canonical Sounds/Delivery tags)", descVi: "Văn bản (hỗ trợ [pause Xs] và thẻ Sounds/Delivery chuẩn)" },
          { name: "voice_id", type: "string", descEn: "Cloned voice UUID or preset:<id>", descVi: "UUID giọng clone hoặc preset:<id>" },
          { name: "speed", type: "number", descEn: "0.5 – 2.0 (default 1.0)", descVi: "0.5 – 2.0 (mặc định 1.0)" },
          { name: "language", type: "string", descEn: "ISO language code or omit for auto", descVi: "Mã ngôn ngữ hoặc bỏ trống để tự động" },
        ],
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "POST", "/api/v1/tts/generate", {
            model_id: ctx.ttsModel,
            text: "Xin chào! [pause 0.5s] Đây là giọng đọc thử nghiệm.",
            speed: 1.0,
            language: "vi",
          }),
      },
      {
        id: "tts-expression-tags",
        method: "GET",
        path: "/api/v1/tts/tags",
        titleEn: "List Expression Tags",
        titleVi: "Danh sách thẻ biểu cảm TTS",
        descEn: "Returns canonical Sound & Delivery tags, pause syntax, delivery instructions, and per-model supported_tags.",
        descVi: "Trả về danh sách thẻ Sounds/Delivery chuẩn, cú pháp nghỉ và supported_tags theo từng model TTS.",
        params: [
          { name: "model_id", type: "string", descEn: "Optional model UUID or HF repo filter", descVi: "Tùy chọn lọc theo UUID hoặc HF repo" },
        ],
        buildSnippet: (lang, ctx) => jsonRequestSnippet(lang, ctx, "GET", "/api/v1/tts/tags"),
      },
      {
        id: "list-generations",
        method: "GET",
        path: "/api/v1/generations",
        titleEn: "List Generations & Outputs",
        titleVi: "Lịch sử bản thu & Tải file",
        descEn: "Fetch the latest 50 generated clips; download WAV files via /api/v1/outputs/{filename}.",
        descVi: "Lấy 50 bản thu gần nhất; tải âm thanh trực tiếp qua /api/v1/outputs/{filename}.",
        buildSnippet: (lang, ctx) => jsonRequestSnippet(lang, ctx, "GET", "/api/v1/generations"),
      },
    ],
  },
  {
    id: "stt",
    titleKey: "apiGroupStt",
    descEn: "Transcribe audio or video files into text, timestamps, SRT, or WebVTT.",
    descVi: "Nhận diện giọng nói từ file âm thanh/video thành văn bản, mốc thời gian, SRT và VTT.",
    endpoints: [
      {
        id: "openai-transcriptions",
        method: "POST",
        path: "/v1/audio/transcriptions",
        titleEn: "OpenAI Audio Transcriptions",
        titleVi: "Chuyển giọng thành chữ (/v1/audio/transcriptions)",
        descEn: "Multipart upload supporting json, verbose_json, text, srt, and vtt outputs.",
        descVi: "Tải file multipart chuẩn /v1/audio/transcriptions, hỗ trợ trả về json, verbose_json, text, srt và vtt.",
        openaiSupported: true,
        params: [
          { name: "file", type: "file", required: true, descEn: "Audio file (.wav, .mp3, .m4a...)", descVi: "File âm thanh (.wav, .mp3, .m4a...)" },
          { name: "model", type: "string", descEn: "STT model ID or repo ID", descVi: "Model STT hoặc HF repo ID" },
          { name: "language", type: "string", descEn: "Optional language code (e.g. vi, en)", descVi: "Mã ngôn ngữ tùy chọn (vd: vi, en)" },
          { name: "response_format", type: "string", descEn: "json | verbose_json | text | srt | vtt", descVi: "json | verbose_json | text | srt | vtt" },
        ],
        buildSnippet: (lang, ctx) =>
          multipartSnippet(lang, ctx, "/v1/audio/transcriptions", "file", "audio.mp3", [
            ["model", ctx.sttModel],
            ["response_format", "verbose_json"],
          ]),
      },
      {
        id: "native-stt-transcribe",
        method: "POST",
        path: "/api/v1/stt/transcribe",
        titleEn: "Transcribe Audio or Video (Native)",
        titleVi: "Chuyển Audio/Video thành chữ & Phụ đề",
        descEn: "Automatically extracts 16kHz audio via FFmpeg from video/audio and returns text, segments, srt, and vtt.",
        descVi: "Tự động tách tiếng 16kHz bằng FFmpeg từ cả video/audio, trả về đủ text, segments, srt và vtt.",
        params: [
          { name: "file", type: "file", required: true, descEn: "Audio or video file (mp4, mov, mp3, wav...)", descVi: "File âm thanh hoặc video (mp4, mov, mp3, wav...)" },
          { name: "model_id", type: "string", descEn: "Optional STT model UUID/repo", descVi: "UUID hoặc repo model STT" },
          { name: "language", type: "string", descEn: "auto or ISO language code", descVi: "auto hoặc mã ngôn ngữ" },
          { name: "task", type: "string", descEn: "transcribe (default) or translate", descVi: "transcribe (mặc định) hoặc translate" },
        ],
        buildSnippet: (lang, ctx) =>
          multipartSnippet(lang, ctx, "/api/v1/stt/transcribe", "file", "video.mp4", [
            ["model_id", ctx.sttModel],
            ["language", "auto"],
            ["task", "transcribe"],
          ]),
      },
    ],
  },
  {
    id: "voices",
    titleKey: "apiGroupVoices",
    descEn: "Manage voice profiles, upload clone samples, and preview cloned voices.",
    descVi: "Quản lý danh sách giọng đọc, tải file mẫu nhân bản và nghe thử giọng clone.",
    endpoints: [
      {
        id: "list-voices",
        method: "GET",
        path: "/api/v1/voices",
        titleEn: "List Voice Profiles & Presets",
        titleVi: "Danh sách giọng đã lưu & giọng mẫu",
        descEn: "Queries `voice_profiles` for both cloned voices and installed TTS model preset voices (`type=all` by default), enriched with gender, age, accent, style, supported_tags, expression_support, and compatible_models (for cloned voices).",
        descVi: "Truy vấn bảng `voice_profiles` trả về cả giọng nhân bản lẫn giọng mẫu của các TTS model đang cài (`type=all` mặc định), kèm đầy đủ gender, age, accent, style, supported_tags, expression_support và compatible_models (cho giọng clone).",
        params: [
          { name: "type", type: "string", descEn: "all (default), cloned, or preset", descVi: "all (mặc định), cloned hoặc preset" },
          { name: "model_id", type: "string", descEn: "Optional TTS model UUID or HF repo filter", descVi: "Tùy chọn lọc theo UUID hoặc HF repo" },
          { name: "favorite", type: "boolean", descEn: "Filter by favorite voices (true/false)", descVi: "Lọc theo giọng yêu thích (true/false)" },
        ],
        buildSnippet: (lang, ctx) => jsonRequestSnippet(lang, ctx, "GET", "/api/v1/voices"),
      },
      {
        id: "get-voice",
        method: "GET",
        path: "/api/v1/voices/{voice_id}",
        titleEn: "Get Voice Details & Expression Support",
        titleVi: "Chi tiết giọng đọc & khả năng hỗ trợ ngữ điệu",
        descEn: "Lookup any voice by UUID, display name (e.g. `Heart`), `preset_voice_id` (e.g. `af_heart`), or `preset:...`. Returns full attributes, `supported_tags`, `expression_support`, `delivery_instructions`, `compatible_models` (for cloned voices), and `usage_hint`.",
        descVi: "Tra cứu một giọng theo UUID, tên hiển thị (VD: `Heart`), `preset_voice_id` (VD: `af_heart`) hoặc `preset:...`. Trả về đầy đủ thuộc tính, `supported_tags`, `expression_support`, `delivery_instructions`, `compatible_models` và `usage_hint`.",
        params: [
          { name: "voice_id", type: "string", required: true, descEn: "Voice UUID, name, preset_voice_id, or preset:...", descVi: "UUID, tên giọng, preset_voice_id hoặc preset:..." },
          { name: "model_id", type: "string", descEn: "Optional target TTS model for cloned voices", descVi: "Tùy chọn model TTS đích cho giọng clone" },
        ],
        buildSnippet: (lang, ctx) => jsonRequestSnippet(lang, ctx, "GET", "/api/v1/voices/Heart"),
      },
      {
        id: "create-voice",
        method: "POST",
        path: "/api/v1/voices",
        titleEn: "Create Voice Profile",
        titleVi: "Tạo hồ sơ giọng mới",
        descEn: "Creates a new voice profile container before uploading sample audio.",
        descVi: "Tạo hồ sơ giọng đọc mới trước khi tải đoạn thu âm mẫu lên.",
        params: [
          { name: "name", type: "string", required: true, descEn: "Display name", descVi: "Tên hiển thị" },
          { name: "language", type: "string", descEn: "Language code (default vi)", descVi: "Mã ngôn ngữ (mặc định vi)" },
          { name: "description", type: "string", descEn: "Optional short notes", descVi: "Mô tả ngắn" },
        ],
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "POST", "/api/v1/voices", {
            name: "Minh Anh Clone",
            language: "vi",
            description: "Warm storytelling voice",
          }),
      },
      {
        id: "upload-voice-sample",
        method: "POST",
        path: "/api/v1/voices/{voice_id}/samples",
        titleEn: "Upload Clone Sample",
        titleVi: "Tải âm thanh mẫu để nhân bản",
        descEn: "Uploads audio/video, optionally trims (<=15s), denoises, and auto-transcribes reference text.",
        descVi: "Tải file audio/video, cắt đoạn (<=15s), lọc nhiễu và tự động bóc lời thoại mẫu.",
        params: [
          { name: "file", type: "file", required: true, descEn: "Reference audio/video", descVi: "File audio hoặc video mẫu" },
          { name: "trim_start_sec", type: "number", descEn: "Optional clip start (sec)", descVi: "Giây bắt đầu cắt" },
          { name: "trim_end_sec", type: "number", descEn: "Optional clip end (sec)", descVi: "Giây kết thúc cắt" },
          { name: "clean_audio", type: "boolean", descEn: "Apply speech denoise & silence trim", descVi: "Lọc tạp âm & cắt khoảng lặng" },
        ],
        buildSnippet: (lang, ctx) =>
          multipartSnippet(
            lang,
            ctx,
            "/api/v1/voices/VOICE_ID/samples",
            "file",
            "sample.wav",
            [
              ["trim_start_sec", "0"],
              ["trim_end_sec", "10"],
              ["clean_audio", "true"],
              ["auto_transcribe", "true"],
            ],
          ),
      },
      {
        id: "preview-voice",
        method: "POST",
        path: "/api/v1/voices/{voice_id}/preview",
        titleEn: "Preview Cloned Voice",
        titleVi: "Nghe thử giọng vừa nhân bản",
        descEn: "Synthesizes a short test clip using the specified cloned voice profile.",
        descVi: "Tạo nhanh một đoạn âm thanh ngắn để kiểm tra chất lượng giọng nhân bản.",
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "POST", "/api/v1/voices/VOICE_ID/preview", {
            text: "Xin chào! Đây là giọng nhân bản thử nghiệm.",
            model_id: ctx.ttsModel,
            speed: 1.0,
          }),
      },
    ],
  },
  {
    id: "models",
    titleKey: "apiGroupModels",
    descEn: "Inspect installed models, built-in model preset voices, and load/unload runtime slots.",
    descVi: "Xem các mô hình đã cài, lấy danh sách giọng sẵn của mô hình và bật/giải phóng bộ nhớ.",
    endpoints: [
      {
        id: "openai-list-models",
        method: "GET",
        path: "/v1/models",
        titleEn: "List Models (/v1/models)",
        titleVi: "Danh sách mô hình (/v1/models)",
        descEn: "Returns all locally installed TTS/STT models formatted in standard /v1/models schema. Use GET /api/v1/models for capabilities and supported_tags.",
        descVi: "Trả về các mô hình TTS/STT đã cài theo chuẩn /v1/models. Dùng GET /api/v1/models để xem capabilities và supported_tags.",
        openaiSupported: true,
        buildSnippet: (lang, ctx) => jsonRequestSnippet(lang, ctx, "GET", "/v1/models"),
      },
      {
        id: "model-preset-voices",
        method: "GET",
        path: "/api/v1/models/{model_id}/voices",
        titleEn: "Get Built-in Model Voices",
        titleVi: "Lấy giọng đọc có sẵn của mô hình",
        descEn: "Discovers built-in preset voices provided by models such as VieNeu-TTS or Kokoro.",
        descVi: "Trả về các giọng đọc tích hợp sẵn bên trong mô hình (vd: VieNeu-TTS, Kokoro).",
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "GET", "/api/v1/models/MODEL_ID/voices"),
      },
      // Set from the web app only, so the desktop app does not list it.
      ...(import.meta.env.VITE_WEB_APP === "true"
        ? [
            {
              id: "model-default-voice",
              method: "PUT",
              path: "/api/v1/models/{model_id}/default-voice",
              titleEn: "Set a Model's Default Voice",
              titleVi: "Đặt giọng mặc định cho mô hình",
              descEn: "Sets the voice used when a request names none: `preset:<id>` or a saved voice ID. Send `null` to restore the model's built-in default.",
              descVi: "Đặt giọng dùng khi yêu cầu không chỉ định giọng: `preset:<id>` hoặc ID giọng đã lưu. Gửi `null` để khôi phục mặc định gốc của mô hình.",
              buildSnippet: (lang, ctx) =>
                jsonRequestSnippet(lang, ctx, "PUT", "/api/v1/models/MODEL_ID/default-voice", {
                  voice_id: "preset:af_heart",
                }),
            } satisfies ApiEndpointDoc,
          ]
        : []),
      {
        id: "model-load-unload",
        method: "POST",
        path: "/api/v1/models/{model_id}/load",
        titleEn: "Preload / Unload All Models",
        titleVi: "Nạp sẵn hoặc giải phóng toàn bộ mô hình",
        descEn: "Warm a model in memory via /load, or free all slots via POST /api/v1/models/unload-all.",
        descVi: "Nạp trước mô hình vào RAM/VRAM qua /load, hoặc giải phóng hết bằng POST /api/v1/models/unload-all.",
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "POST", "/api/v1/models/MODEL_ID/load"),
      },
    ],
  },
  {
    id: "production",
    titleKey: "apiGroupProduction",
    descEn: "Multi-speaker dialogues, SRT subtitle dubbing, CSV/JSON batch jobs, and M4B audiobooks.",
    descVi: "Xuất hội thoại nhiều người, lồng tiếng phụ đề SRT, chạy hàng loạt và đóng gói sách nói M4B.",
    endpoints: [
      {
        id: "dialogue-render",
        method: "POST",
        path: "/api/v1/tts/dialogue",
        titleEn: "Render Multi-Speaker Dialogue",
        titleVi: "Tạo hội thoại nhiều người nói",
        descEn: "Synthesizes speaker turns sequentially, mixes pauses, normalizes LUFS, and outputs audio.",
        descVi: "Đọc từng lượt hội thoại theo giọng riêng, ghép khoảng nghỉ và cân bằng âm lượng LUFS.",
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "POST", "/api/v1/tts/dialogue", {
            default_model_id: ctx.ttsModel,
            pause_between_sec: 0.35,
            output_format: "mp3",
            lines: [
              { speaker: "Host", text: "Chào mừng đến với podcast hôm nay.", speed: 1.0 },
              { speaker: "Guest", text: "Rất vui được trò chuyện cùng bạn!", speed: 1.0 },
            ],
          }),
      },
      {
        id: "dub-video-upload",
        method: "POST",
        path: "/api/v1/dubbing/video",
        titleEn: "Upload Source Video",
        titleVi: "Tải lên video gốc",
        descEn:
          "Uploads a video (MP4, MOV, MKV, WEBM, AVI, M4V, TS; up to 2 GB) and returns video_upload_id. Uploads expire after 24 hours without use.",
        descVi:
          "Tải lên video (MP4, MOV, MKV, WEBM, AVI, M4V, TS; tối đa 2 GB) và trả về video_upload_id. File tự xóa sau 24 giờ không dùng.",
        buildSnippet: (lang, ctx) =>
          multipartSnippet(lang, ctx, "/api/v1/dubbing/video", "file", "video.mp4", []),
      },
      {
        id: "dub-srt",
        method: "POST",
        path: "/api/v1/dubbing/srt",
        titleEn: "Dub SRT Subtitles",
        titleVi: "Lồng tiếng khớp mốc thời gian .SRT",
        descEn: "Synthesizes each subtitle cue and time-stretches audio to align with SRT timestamps.",
        descVi: "Đọc từng câu phụ đề và tự co giãn tốc độ để khớp chính xác mốc giờ trong file SRT.",
        params: [
          {
            name: "video_upload_id",
            type: "string",
            descEn: "Video from /api/v1/dubbing/video. Use with output_format \"mp4\".",
            descVi: "Video từ /api/v1/dubbing/video. Dùng với output_format \"mp4\".",
          },
        ],
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "POST", "/api/v1/dubbing/srt", {
            default_model_id: ctx.ttsModel,
            time_stretch: true,
            output_format: "wav",
            srt_text: "1\n00:00:00,000 --> 00:00:02,500\nXin chào mọi người.",
          }),
      },
      {
        id: "batch-tts",
        method: "POST",
        path: "/api/v1/batch",
        titleEn: "Batch TTS Export (ZIP)",
        titleVi: "Tạo hàng loạt & Đóng gói ZIP",
        descEn: "Synthesizes multiple items or CSV rows and bundles generated files into a downloadable archive.",
        descVi: "Tạo nhiều file âm thanh cùng lúc từ danh sách JSON/CSV và nén thành file ZIP.",
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "POST", "/api/v1/batch", {
            default_model_id: ctx.ttsModel,
            output_format: "wav",
            bundle_zip: true,
            items: [
              { id: "line_01", text: "Câu mở đầu.", speed: 1.0 },
              { id: "line_02", text: "Câu kết thúc.", speed: 1.05 },
            ],
          }),
      },
      {
        id: "audiobook-export",
        method: "POST",
        path: "/api/v1/audiobook/export",
        titleEn: "Export M4B Audiobook",
        titleVi: "Xuất sách nói theo chương (.M4B)",
        descEn: "Renders chapters and embeds chapter markers into an .m4b audiobook container.",
        descVi: "Tổng hợp từng chương và gắn mục lục chương hoàn chỉnh vào file sách nói .m4b.",
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, ctx, "POST", "/api/v1/audiobook/export", {
            title: "Voice Studio Guide",
            author: "Studio",
            default_model_id: ctx.ttsModel,
            chapters: [{ title: "Chapter 1", text: "Nội dung chương một.", speed: 1.0 }],
          }),
      },
    ],
  },
  {
    id: "system",
    titleKey: "apiGroupSystem",
    descEn: "Health probe, hardware/RAM telemetry, queued jobs, and real-time Server-Sent Events.",
    descVi: "Kiểm tra kết nối, theo dõi RAM/VRAM, hàng đợi tác vụ và luồng sự kiện thời gian thực (SSE).",
    endpoints: [
      {
        id: "health",
        method: "GET",
        path: "/health",
        titleEn: "Health Check",
        titleVi: "Kiểm tra máy chủ (Health)",
        descEn: "Lightweight liveness probe (exempt from Bearer auth).",
        descVi: "Kiểm tra nhanh trạng thái hoạt động của engine (không cần Bearer token).",
        buildSnippet: (lang, ctx) =>
          jsonRequestSnippet(lang, { ...ctx, includeAuthHeader: false }, "GET", "/health"),
      },
      {
        id: "system-status",
        method: "GET",
        path: "/api/v1/system/status",
        titleEn: "System Status & Pool Telemetry",
        titleVi: "Thông số hệ thống, RAM & Model đang bật",
        descEn: "Returns host hardware profile, memory usage, loaded model slots, and recent queue jobs.",
        descVi: "Trả về cấu hình phần cứng, RAM/VRAM, các model đang giữ nóng và tác vụ đang chạy.",
        buildSnippet: (lang, ctx) => jsonRequestSnippet(lang, ctx, "GET", "/api/v1/system/status"),
      },
      {
        id: "events-sse",
        method: "GET",
        path: "/api/v1/events",
        titleEn: "Realtime SSE Stream",
        titleVi: "Luồng sự kiện thời gian thực (SSE)",
        descEn: "Streams download.progress, job.status, and pool.status updates over text/event-stream.",
        descVi: "Nhận tiến độ tải model, trạng thái job và pool model qua Server-Sent Events.",
        buildSnippet: (lang, ctx) => {
          if (lang === "javascript") {
            return `const es = new EventSource("${ctx.baseUrl}/api/v1/events");
es.addEventListener("download.progress", (e) => {
  console.log("Download:", JSON.parse(e.data));
});
es.addEventListener("pool.status", (e) => {
  console.log("Pool:", JSON.parse(e.data));
});`;
          }
          if (lang === "python") {
            const headersLine = ctx.includeAuthHeader
              ? `headers = {"Authorization": "Bearer ${ctx.apiKey}"}\n`
              : "";
            const headersArg = ctx.includeAuthHeader ? ", headers=headers" : "";
            return `import requests

${headersLine}with requests.get("${ctx.baseUrl}/api/v1/events"${headersArg}, stream=True) as res:
    res.raise_for_status()
    for line in res.iter_lines(decode_unicode=True):
        if line:
            print(line)`;
          }
          if (lang === "rust") {
            const bearerChain = ctx.includeAuthHeader
              ? `\n    .bearer_auth("${ctx.apiKey}")`
              : "";
            return `use reqwest::Client;

let mut res = Client::new()
    .get("${ctx.baseUrl}/api/v1/events")${bearerChain}
    .send()
    .await?
    .error_for_status()?;

while let Some(chunk) = res.chunk().await? {
    print!("{}", String::from_utf8_lossy(&chunk));
}`;
          }
          return `curl -N -sS "${ctx.baseUrl}/api/v1/events"${authHeaderCurl(ctx)}`;
        },
      },
    ],
  },
];

export const MCP_TOOLS_REFERENCE: McpToolDoc[] = [
  {
    name: "list_models",
    params: "()",
    descEn: "List installed TTS/STT models, capabilities, supported_tags, and active memory pool slots.",
    descVi: "Liệt kê các mô hình TTS/STT đã cài kèm capabilities, supported_tags và trạng thái RAM/VRAM.",
  },
  {
    name: "list_expression_tags",
    params: "(model_id?)",
    descEn: "List canonical Sound & Delivery expression tags, pause syntax, delivery instructions, and per-model supported_tags.",
    descVi: "Liệt kê thẻ âm thanh/biểu cảm chuẩn, cú pháp nghỉ và danh sách supported_tags theo từng model TTS.",
  },
  {
    name: "inspect_hf_model",
    params: "(repo_id)",
    descEn: "Inspect Hugging Face repo compatibility, disk size, and security flags.",
    descVi: "Kiểm tra độ tương thích phần cứng, dung lượng và độ an toàn của repo HF.",
  },
  {
    name: "install_hf_model",
    params: "(repo_id, driver_override?)",
    descEn: "Download and install a safe Hugging Face TTS/STT model.",
    descVi: "Tải và cài đặt mô hình an toàn từ Hugging Face.",
  },
  {
    name: "list_voices",
    params: "(model_id?, voice_type?, include_presets?)",
    descEn: "List cloned and model preset voice profiles with gender, age, accent, style, supported_tags, expression_support, and compatible_models (for cloned voices).",
    descVi: "Xem toàn bộ hồ sơ giọng nhân bản và giọng mẫu kèm giới tính, độ tuổi, vùng miền, phong cách, supported_tags, expression_support và compatible_models.",
  },
  {
    name: "get_voice",
    params: "(voice, model_id?)",
    descEn: "Inspect a single voice by UUID, name (e.g. 'Heart'), preset_voice_id ('af_heart'), or 'preset:...'. Returns full metadata, supported_tags, expression_support, delivery_instructions, compatible_models, and usage_hint.",
    descVi: "Tra cứu chi tiết 1 giọng theo UUID, tên (VD: 'Heart'), preset_voice_id ('af_heart') hoặc 'preset:...', kèm đầy đủ thuộc tính, supported_tags, expression_support, delivery_instructions và usage_hint.",
  },
  {
    name: "clone_voice",
    params: "(name, audio_path, language?, transcript?, auto_transcribe?)",
    descEn: "Create a cloned voice profile from a local audio/video file.",
    descVi: "Tạo giọng nhân bản mới từ file âm thanh/video có sẵn trên máy.",
  },
  {
    name: "speak_text",
    params: "(text, model_id?, voice?, speed?, language?, emotion?, style_prompt?)",
    descEn: "Generate speech audio (supports [pause Xs], canonical Sounds/Delivery tags, emotion, and style_prompt) to a local WAV.",
    descVi: "Chuyển văn bản (hỗ trợ [pause Xs], thẻ Sounds/Delivery chuẩn, emotion và style_prompt) thành file WAV.",
  },
  {
    name: "transcribe_audio",
    params: "(audio_path, model_id?, language?, response_format?)",
    descEn: "Transcribe local audio into JSON, SRT, or WebVTT.",
    descVi: "Nhận diện file âm thanh thành văn bản, phụ đề SRT hoặc WebVTT.",
  },
  {
    name: "render_dialogue",
    params: "(lines, default_model_id?, pause_between_sec?, output_format?)",
    descEn: "Synthesize multi-speaker dialogue audio from speaker turns.",
    descVi: "Tạo file hội thoại nhiều người nói hoàn chỉnh.",
  },
  {
    name: "dub_srt",
    params: "(srt_text, default_model_id?, default_voice_id?, time_stretch?, output_format?)",
    descEn: "Dub SRT subtitle content synced to original timestamps.",
    descVi: "Lồng tiếng khớp chính xác mốc thời gian phụ đề SRT.",
  },
  {
    name: "export_audiobook",
    params: "(title, chapters, author?, default_model_id?, default_voice_id?)",
    descEn: "Synthesize chapters and package a chaptered .m4b audiobook.",
    descVi: "Đọc từng chương và đóng gói sách nói .m4b có mục lục.",
  },
  {
    name: "get_job_status",
    params: "(job_id)",
    descEn: "Check status and progress of a queued or running job.",
    descVi: "Kiểm tra tiến độ và kết quả của tác vụ nền.",
  },
  {
    name: "get_system_status",
    params: "()",
    descEn: "Inspect host hardware, loaded pool slots, and queue summary.",
    descVi: "Xem thông tin phần cứng, model đang nạp và hàng đợi tác vụ.",
  },
];

export type McpInstallTarget = "prompt" | "claude" | "codex" | "gemini";

export function buildMcpInstallSnippet(
  target: McpInstallTarget,
  opts: {
    mcpUrl: string;
    bearerToken: string | null;
    lanMode: boolean;
    locale: Locale;
  },
): string {
  const includeAuth = opts.lanMode && Boolean(opts.bearerToken);

  if (target === "claude") {
    return includeAuth
      ? `claude mcp add --transport http voice-studio "${opts.mcpUrl}" --header "Authorization: Bearer ${opts.bearerToken}"`
      : `claude mcp add --transport http voice-studio "${opts.mcpUrl}"`;
  }

  if (target === "codex") {
    return includeAuth
      ? `export VOICE_STUDIO_API_KEY="${opts.bearerToken}"\ncodex mcp add voice-studio --url "${opts.mcpUrl}" --bearer-token-env-var VOICE_STUDIO_API_KEY`
      : `codex mcp add voice-studio --url "${opts.mcpUrl}"`;
  }

  if (target === "gemini") {
    return includeAuth
      ? `gemini mcp add --transport http voice-studio "${opts.mcpUrl}" -H "Authorization: Bearer ${opts.bearerToken}"`
      : `gemini mcp add --transport http voice-studio "${opts.mcpUrl}"`;
  }

  const serverJson = JSON.stringify(
    {
      mcpServers: {
        "voice-studio": {
          type: "streamable-http",
          url: opts.mcpUrl,
          ...(includeAuth
            ? { headers: { Authorization: `Bearer ${opts.bearerToken}` } }
            : {}),
        },
      },
    },
    null,
    2,
  );

  if (opts.locale === "vi") {
    return `Hãy thêm Voice Studio MCP Server (Streamable HTTP) vào cấu hình MCP của bạn bằng JSON bên dưới, sau đó gọi tool \`list_models\` hoặc \`get_system_status\` để kiểm tra kết nối thành công:\n\n${serverJson}`;
  }

  return `Add the Voice Studio MCP Server (Streamable HTTP) to your MCP configuration using the JSON below, then call \`list_models\` or \`get_system_status\` to verify the connection:\n\n${serverJson}`;
}
