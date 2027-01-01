import { useEffect, useRef, useState } from 'react'
import './App.css'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '/api'
const MAX_FILE_SIZE = 5 * 1024 * 1024
const CLASS_NAMES = [
  'plane',
  'car',
  'bird',
  'cat',
  'deer',
  'dog',
  'frog',
  'horse',
  'ship',
  'truck',
]

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function App() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [prediction, setPrediction] = useState('')
  const [results, setResults] = useState([])
  const inputRef = useRef(null)
  const previewUrlRef = useRef('')

  useEffect(
    () => () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    },
    [],
  )

  const showPreview = (nextFile) => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    const url = nextFile ? URL.createObjectURL(nextFile) : ''
    previewUrlRef.current = url
    setPreviewUrl(url)
  }

  const acceptFile = (nextFile) => {
    if (!nextFile) return
    if (!nextFile.type.startsWith('image/')) {
      setError('Please choose an image file.')
      return
    }
    if (nextFile.size > MAX_FILE_SIZE) {
      setError('That image is larger than 5 MB.')
      return
    }
    setError('')
    setPrediction('')
    setResults([])
    setFile(nextFile)
    showPreview(nextFile)
  }

  const reset = () => {
    setFile(null)
    showPreview(null)
    setPrediction('')
    setResults([])
    setError('')
    if (inputRef.current) inputRef.current.value = ''
  }

  const handleDrop = (event) => {
    event.preventDefault()
    setIsDragging(false)
    acceptFile(event.dataTransfer.files?.[0])
  }

  const handlePredict = async () => {
    if (!file || loading) return
    setLoading(true)
    setError('')
    setPrediction('')
    setResults([])

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        let detail = ''
        try {
          const body = await response.json()
          detail = typeof body.detail === 'string' ? body.detail : ''
        } catch {
          detail = ''
        }
        throw new Error(detail || `Request failed with status ${response.status}`)
      }

      const data = await response.json()
      const raw = data.probabilities ?? {}
      const names = new Set([...CLASS_NAMES, ...Object.keys(raw)])
      const entries = Array.from(names, (name) => ({
        name,
        value: Number(raw[name]) || 0,
      }))
      if (entries.length === 0) {
        throw new Error('The server returned no probabilities.')
      }

      const total = entries.reduce((sum, entry) => sum + entry.value, 0)
      if (total <= 0) {
        throw new Error('The server returned no probabilities.')
      }
      const scale = total > 1.5 ? 1 : 100
      const sorted = entries
        .map((entry) => ({ name: entry.name, percent: entry.value * scale }))
        .sort((a, b) => b.percent - a.percent)
      const topName =
        typeof data.top === 'string' && sorted.some((item) => item.name === data.top)
          ? data.top
          : sorted[0].name

      setPrediction(topName)
      setResults(sorted)
    } catch (err) {
      setError(
        err instanceof Error && err.message
          ? err.message
          : 'Could not reach the prediction server. Is the backend running?',
      )
    } finally {
      setLoading(false)
    }
  }

  const topResult = results.find((item) => item.name === prediction) ?? results[0]

  return (
    <main className="page">
      <header className="hero">
        <div className="eyebrow">ResNet · CIFAR-10 · 94% test accuracy</div>
        <h1>CIFAR-10 Image Classifier</h1>
        <p className="subtitle">
          Upload a small image and watch the network sort it into one of ten classes.
        </p>
      </header>

      <section className="card upload-card">
        <div
          className={`dropzone ${isDragging ? 'dragging' : ''}`}
          role="button"
          tabIndex={0}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault()
              inputRef.current?.click()
            }
          }}
          onDragEnter={(event) => {
            event.preventDefault()
            setIsDragging(true)
          }}
          onDragOver={(event) => {
            event.preventDefault()
            setIsDragging(true)
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            hidden
            onChange={(event) => acceptFile(event.target.files?.[0])}
          />
          {previewUrl ? (
            <div className="preview-wrap">
              <img className="preview" src={previewUrl} alt="Selected image preview" />
              <div className="preview-meta">
                <span className="file-name">{file.name}</span>
                <span>{formatSize(file.size)}</span>
              </div>
            </div>
          ) : (
            <div className="dropzone-empty">
              <div className="upload-icon" aria-hidden="true">
                ↑
              </div>
              <p>
                <strong>Click to upload</strong> or drag and drop
              </p>
              <span>PNG, JPG, WEBP · up to 5 MB</span>
            </div>
          )}
        </div>

        <div className="actions">
          <button
            type="button"
            className="primary"
            onClick={handlePredict}
            disabled={!file || loading}
          >
            {loading ? 'Classifying…' : 'Classify image'}
          </button>
          {file && (
            <button type="button" className="ghost" onClick={reset} disabled={loading}>
              Clear
            </button>
          )}
        </div>

        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}

        <p className="hint">
          This demo model is trained on 32×32 CIFAR-10 images, so predictions make the most
          sense on small, CIFAR-like pictures.
        </p>
      </section>

      {results.length > 0 && (
        <section className="card results-card">
          <div className="result-header">
            <div>
              <span className="result-label">Top prediction</span>
              <h2>{prediction}</h2>
            </div>
            <div className="top-score">{topResult.percent.toFixed(1)}%</div>
          </div>
          <ul className="bars">
            {results.map((item) => (
              <li
                key={item.name}
                className={item.name === prediction ? 'bar-row top' : 'bar-row'}
              >
                <span className="bar-name">{item.name}</span>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{ width: `${Math.min(100, Math.max(0, item.percent))}%` }}
                  />
                </div>
                <span className="bar-value">{item.percent.toFixed(1)}%</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </main>
  )
}

export default App
