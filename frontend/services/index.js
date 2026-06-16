/**
 * 后端 API 客户端
 * @see docs/04_API接口设计.md
 */
import axios from 'axios'

const client = axios.create({
  baseURL: '/api',
  timeout: 120000,
})

client.interceptors.response.use(
  (res) => res,
  (err) => {
    const msg = formatApiError(err)
    return Promise.reject(new Error(msg))
  },
)

/** 将 axios 错误转为用户可读文案 */
export function formatApiError(err) {
  if (!err.response) {
    if (err.code === 'ECONNABORTED') return '请求超时，请稍后重试'
    return '无法连接后端，请确认 titanium-agent 已启动（端口 8000）'
  }
  const status = err.response.status
  const detail = err.response.data?.detail
  const detailStr =
    typeof detail === 'string' ? detail : detail ? JSON.stringify(detail) : err.message
  if (status >= 500) return `服务器错误 (${status})：${detailStr}`
  if (status === 404) return `接口不存在 (404)：${detailStr}`
  return detailStr || `请求失败 (${status})`
}

/** POST /api/chat */
export function postChat(sessionId, message) {
  return client.post('/chat', { session_id: sessionId, message }).then((r) => r.data)
}

/** POST /api/predict */
export function postPredict(payload) {
  return client.post('/predict', payload).then((r) => r.data)
}

/** POST /api/design */
export function postDesign(payload) {
  return client.post('/design', payload).then((r) => r.data)
}

/** GET /api/history/{session_id} */
export function getHistory(sessionId) {
  return client.get(`/history/${encodeURIComponent(sessionId)}`).then((r) => r.data)
}

/** DELETE /api/history/{session_id} */
export function deleteHistory(sessionId) {
  return client.delete(`/history/${encodeURIComponent(sessionId)}`).then((r) => r.data)
}

/** GET /api/dataset/overview */
export function getDatasetOverview() {
  return client.get('/dataset/overview', { timeout: 30000 }).then((r) => r.data)
}

/** GET /api/dataset/strength-distribution */
export function getStrengthDistribution() {
  return client.get('/dataset/strength-distribution', { timeout: 30000 }).then((r) => r.data)
}

/** GET /api/dataset/elongation-distribution */
export function getElongationDistribution() {
  return client.get('/dataset/elongation-distribution', { timeout: 30000 }).then((r) => r.data)
}

/** GET /api/dataset/element-distribution */
export function getElementDistribution(element) {
  const params = element ? { element } : {}
  return client.get('/dataset/element-distribution', { params, timeout: 30000 }).then(
    (r) => r.data,
  )
}

export function getDatasetSamples(params = {}) {
  return client.get('/dataset/samples', { params, timeout: 30000 }).then((r) => r.data)
}

export function getProcessSummary() {
  return client.get('/dataset/process-summary', { timeout: 30000 }).then((r) => r.data)
}

export function getTransitionTemperatureDistribution() {
  return client
    .get('/dataset/transition-temperature-distribution', { timeout: 30000 })
    .then((r) => r.data)
}

export function getDataQuality() {
  return client.get('/dataset/quality', { timeout: 30000 }).then((r) => r.data)
}

export function postSimilarSamples(composition, topK = 5) {
  return client
    .post('/dataset/similar', { composition, top_k: topK }, { timeout: 30000 })
    .then((r) => r.data)
}

export default client
