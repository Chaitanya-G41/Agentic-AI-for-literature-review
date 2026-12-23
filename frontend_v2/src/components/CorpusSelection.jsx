import { useEffect, useState } from 'react'
import styles from './CorpusSelection.module.css'

export async function reviewRequest(url, options = {}) {
  const response = await fetch(url, options)
  const result = await response.json()
  if (!response.ok) throw new Error(result.detail || 'Request failed')
  return result
}

export async function addArxiv(papers, query, allowVersions = false) {
  const result = await reviewRequest('/api/download-papers', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ papers, query, allow_versions: allowVersions }),
  })
  const uncertain = (result.failures || []).filter(p => p.confirmation_required)
  if (uncertain.length && window.confirm('Different PDF versions are already stored. Keep the selected versions as separate papers?')) {
    const ids = new Set(uncertain.map(p => p.paper_id))
    await addArxiv(papers.filter(p => ids.has(p.arxiv_id || p.id)), query, true)
  }
  const failures = (result.failures || []).filter(p => !p.confirmation_required)
  if (failures.length) throw new Error(failures.map(p => p.paper_id + ' — ' + p.error).join('\n'))
  return result
}

export async function addUploads(files) {
  const results = await Promise.allSettled(files.map(file =>
    reviewRequest('/api/upload-pdf?filename=' + encodeURIComponent(file.name), { method: 'POST', body: file })))
  const errors = results.flatMap((r, i) => r.status === 'rejected' ? [files[i].name + ' — ' + r.reason.message] : [])
  if (errors.length) throw new Error(errors.join('\n'))
}

export default function CorpusSelection({ revision, busy, query, setQuery, onGenerate, onChanged }) {
  const [papers, setPapers] = useState([])
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const refresh = async () => {
    const [corpus, review] = await Promise.all([reviewRequest('/api/corpus'), reviewRequest('/api/review')])
    setPapers(corpus.papers)
    setQuery(review.query || '')
  }
  useEffect(() => { refresh().catch(e => setError(e.message)) }, [revision])

  const update = async (payload) => {
    setSaving(true)
    setError('')
    try {
      await reviewRequest('/api/review', { method: 'POST',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })
      await refresh()
      onChanged?.()
      return true
    } catch (e) { setError(e.message); return false }
    finally { setSaving(false) }
  }
  return <section className={styles.panel} aria-label="Selected corpus">
    <button className={styles.generateButton} disabled={busy || saving || !papers.length} onClick={async () => {
      if (await update({ query })) onGenerate()
    }}>Generate review from selected papers</button>
    <h3>Selected papers ({papers.length})</h3>
    <label>Review topic <input value={query} disabled={busy || saving}
      onChange={e => setQuery(e.target.value)} /></label>
    <button disabled={busy || saving} onClick={() => update({ query })}>Save topic</button>
    {papers.map(p => <div className={styles.row} key={p.paper_id}>
      <span>{p.title} · {(p.sources || []).map(s => s.type).filter((s, i, a) => a.indexOf(s) === i).join(' + ')} · Included</span>
      <button disabled={busy || saving} onClick={() => update({ paper_id: p.paper_id, included: false })}>Remove</button>
    </div>)}
    {error && <p role="alert">{error}</p>}

    <button disabled={busy || saving} onClick={async () => {
      if (!window.confirm('Start a new review with an empty selection? Your PDFs remain stored locally.')) return
      setSaving(true)
      try {
        await reviewRequest('/api/clear-corpus', { method: 'POST' })
        await refresh()
        onChanged?.()
      } catch (e) { setError(e.message) }
      finally { setSaving(false) }
    }}>Start new review</button>
  </section>
}
