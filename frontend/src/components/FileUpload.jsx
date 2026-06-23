import { useState, useRef } from 'react'
import { uploadDocument } from '../api/client'

export default function FileUpload({ onUploadSuccess }) {
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [message, setMessage] = useState(null) // { type: 'success'|'error', text }
  const inputRef = useRef(null)

  async function handleFile(file) {
    if (!file || !file.name.toLowerCase().endsWith('.pdf')) {
      setMessage({ type: 'error', text: 'Please select a PDF file.' })
      return
    }
    setUploading(true)
    setMessage(null)
    try {
      const result = await uploadDocument(file)
      setMessage({
        type: 'success',
        text: `"${result.filename}" ingested — ${result.total_chunks} chunks across ${result.total_pages} pages.`,
      })
      onUploadSuccess?.(result)
    } catch (err) {
      setMessage({ type: 'error', text: err.message })
    } finally {
      setUploading(false)
    }
  }

  function onDrop(e) {
    e.preventDefault()
    setDragging(false)
    handleFile(e.dataTransfer.files[0])
  }

  return (
    <div className="upload-card">
      <h2 className="section-title">Upload Document</h2>
      <div
        className={`dropzone${dragging ? ' dragging' : ''}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf"
          style={{ display: 'none' }}
          onChange={(e) => handleFile(e.target.files[0])}
        />
        {uploading ? (
          <span className="upload-hint">Processing…</span>
        ) : (
          <>
            <span className="upload-icon">📄</span>
            <span className="upload-hint">Drop a PDF here or click to browse</span>
            <span className="upload-sub">AMC / SEBI factsheets supported</span>
          </>
        )}
      </div>
      {message && (
        <p className={`upload-message ${message.type}`}>{message.text}</p>
      )}
    </div>
  )
}
