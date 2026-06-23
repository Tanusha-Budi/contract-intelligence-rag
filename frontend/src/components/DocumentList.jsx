import { deleteDocument } from '../api/client'

export default function DocumentList({ documents, onDelete }) {
  if (!documents.length) return null

  async function handleDelete(doc) {
    if (!window.confirm(`Delete "${doc.filename}" and all its chunks?`)) return
    try {
      await deleteDocument(doc.id)
      onDelete(doc.id)
    } catch (err) {
      alert(`Delete failed: ${err.message}`)
    }
  }

  return (
    <div className="doc-list">
      <h3 className="doc-list-title">Indexed Documents</h3>
      <ul>
        {documents.map((doc) => (
          <li key={doc.id} className="doc-item">
            <span className="doc-name">{doc.filename}</span>
            <span className="doc-meta">{doc.total_pages} pages</span>
            <button
              className="doc-delete"
              onClick={() => handleDelete(doc)}
              title="Delete document"
            >
              ✕
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}
