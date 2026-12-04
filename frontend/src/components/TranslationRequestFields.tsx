import type { AppConfig } from '../api'

const fields = [
  ['max_output_tokens', '最大输出 Token', 1, 131072],
  ['chunk_size', '每批字幕条数', 1, 100],
  ['max_source_chars', '每批待译字符上限', 1, 100000],
  ['max_requests_per_chunk', '每批总请求上限（含恢复）', 1, 64],
  ['max_split_depth', '最大拆分层数', 0, 8],
] as const

export function TranslationRequestFields({ config, disabled, onChange }: {
  config: AppConfig['translation']
  disabled: boolean
  onChange: (key: (typeof fields)[number][0], value: number) => void
}) {
  return <>
    {fields.map(([key, label, min, max]) => <label key={key}>
      <span>{label}</span>
      <input type="number" min={min} max={max} step={1} disabled={disabled} value={config[key]}
        onChange={(event) => onChange(key, Number(event.target.value))} />
    </label>)}
    <p className="muted">输出上限还需符合服务商模型限制。字符上限不含上下文，单条超长字幕会单独请求。长度不足时自动缩小失败批次，所有恢复共用每批请求上限。</p>
  </>
}
