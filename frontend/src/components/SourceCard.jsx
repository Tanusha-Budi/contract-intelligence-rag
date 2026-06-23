import { useState } from 'react'

export default function SourceCard({ source, index }) {
  const [expanded, setExpanded] = useState(false)
  const preview = source.content.slice(0, 160)

  return (
    <div className="source-card">
      <div className="source-header">
        <span className="source-badge">Source {index + 1}</span>
        <span className="source-meta">
          {source.document_name}
          {source.page_number != null && ` · Page ${source.page_number}`}
        </span>
        <button
          className="source-toggle"
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? 'Less ▲' : 'More ▼'}
        </button>
      </div>
      <p className="source-content">
        {expanded ? source.content : `${preview}${source.content.length > 160 ? '…' : ''}`}
      </p>
    </div>
  )
}
