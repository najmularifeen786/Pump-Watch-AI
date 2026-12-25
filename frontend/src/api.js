const base = '/api/v1'
const messages = {
  422: 'Check your survey fields.',
  500: 'The model could not complete this request. Try again.',
  503: 'The service is unavailable or busy. Retry in a moment.'
}

function valid(path, data) {
  if (path === 'health') return data?.status === 'healthy' && data.model_loaded && data.preprocessor_loaded
  if (path === 'model-info') return data?.algorithm && data.classes?.length === 3 && Number.isFinite(data.repair_threshold)
  const scores = Object.values(data?.probabilities || {})
  if (scores.length !== 3 || scores.some(n => !Number.isFinite(n) || n < 0 || n > 1)
      || data.probabilities[data.prediction] !== data.decision_probability
      || !Number.isFinite(data.repair_threshold)) return false
  if (path === 'explain') return Array.isArray(data.contributions) &&
    data.contributions.every(item => typeof item.feature === 'string' && Number.isFinite(item.value))
  if (path === 'reliability') return [data.confidence,data.margin,data.entropy,data.confidence_cutoff].every(Number.isFinite)
    && [data.ood_reasons,data.ood_features,data.missing_fields].every(Array.isArray)
    && data.input_indicators && typeof data.review === 'boolean'
  return true
}

export async function request(path, body) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), path === 'explain' ? 60000 : 15000)
  try {
    const response = await fetch(base + '/' + path, {
      signal: controller.signal, cache:'no-store',
      ...(body ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)} : {})
    })
    const data = await response.json().catch(() => null)
    if (!response.ok) {
      const fields = {}
      if (response.status === 422 && Array.isArray(data?.detail)) {
        for (const item of data.detail) fields[item.loc.at(-1)] = item.msg
      }
      const message = data ? messages[response.status] : null
      throw Object.assign(new Error(message || 'Cannot reach FastAPI. Check the backend connection.'),
        {fields, status:response.status})
    }
    if (!valid(path,data)) throw new Error('Unexpected response from the API. Please retry.')
    return data
  } catch (error) {
    if (controller.signal.aborted) throw new Error('Request timed out. Please retry.')
    if (error instanceof TypeError) throw new Error('Cannot reach FastAPI. Check the backend connection.')
    throw error
  } finally { clearTimeout(timer) }
}
