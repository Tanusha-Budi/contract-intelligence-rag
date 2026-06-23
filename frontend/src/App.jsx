import { useState, useEffect } from 'react'
import FileUpload from './components/FileUpload'
import ChatInterface from './components/ChatInterface'
import DocumentList from './components/DocumentList'
import { listDocuments } from './api/client'

export default function App() {
  const [documents, setDocuments] = useState([])

  useEffect(() => {
    listDocuments()
      .then(setDocuments)
      .catch(() => {}) // backend may not be running yet
  }, [])

  function handleDelete(id) {
    setDocuments((prev) => prev.filter((d) => d.id !== id))
  }

  function handleUploadSuccess(result) {
    setDocuments((prev) => {
      const exists = prev.some((d) => d.id === result.document_id)
      if (exists) return prev
      return [
        { id: result.document_id, filename: result.filename, total_pages: result.total_pages },
        ...prev,
      ]
    })
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-inner">
          <h1 className="app-title">Portfolio Co-Pilot</h1>
          <p className="app-sub">RAG-powered Q&amp;A for AMC &amp; SEBI factsheets</p>
        </div>
      </header>

      <main className="app-main">
        <aside className="sidebar">
          <FileUpload onUploadSuccess={handleUploadSuccess} />
          <DocumentList documents={documents} onDelete={handleDelete} />
        </aside>
        <section className="content">
          <ChatInterface />
        </section>
      </main>
    </div>
  )
}
