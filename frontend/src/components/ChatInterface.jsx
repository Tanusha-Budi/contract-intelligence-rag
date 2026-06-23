import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { askQuestion } from '../api/client'
import SourceCard from './SourceCard'

function ClarificationBubble({ msg, onSelect }) {
  return (
    <div className="msg msg-assistant">
      <p style={{ marginBottom: '0.75rem' }}>{msg.question}</p>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
        {msg.options.map((opt) => (
          <button
            key={opt}
            onClick={() => onSelect(opt)}
            style={{
              textAlign: 'left',
              padding: '0.4rem 0.75rem',
              borderRadius: '6px',
              border: '1px solid var(--color-border)',
              background: 'var(--color-surface)',
              cursor: 'pointer',
              fontSize: '0.85rem',
            }}
          >
            {opt}
          </button>
        ))}
      </div>
    </div>
  )
}

function Message({ msg, onClarify }) {
  if (msg.role === 'user') {
    return (
      <div className="msg msg-user">
        <p>{msg.text}</p>
      </div>
    )
  }

  if (msg.type === 'clarification') {
    return <ClarificationBubble msg={msg} onSelect={onClarify} />
  }

  return (
    <div className="msg msg-assistant">
      {msg.loading ? (
        <span className="thinking">Thinking…</span>
      ) : msg.error ? (
        <p className="msg-error">{msg.error}</p>
      ) : (
        <>
          <div className="answer-text">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.answer}</ReactMarkdown>
          </div>
          {msg.sources?.length > 0 && (
            <div className="sources">
              <p className="sources-label">Retrieved chunks</p>
              {msg.sources.map((src, i) => (
                <SourceCard key={i} source={src} index={i} />
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}

export default function ChatInterface() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [pendingQuestion, setPendingQuestion] = useState(null)
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  async function sendQuestion(question) {
    setLoading(true)
    const placeholderId = Date.now()
    const placeholder = { id: placeholderId, role: 'assistant', loading: true }
    setMessages((prev) => [...prev, placeholder])

    try {
      const data = await askQuestion(question)

      if (data.type === 'clarification') {
        // Save the original question so we can re-send with user's chosen doc
        setPendingQuestion(question)
        setMessages((prev) =>
          prev.map((m) =>
            m.id === placeholderId
              ? { ...m, loading: false, type: 'clarification', question: data.question, options: data.options }
              : m
          )
        )
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === placeholderId
              ? { ...m, loading: false, type: 'answer', answer: data.answer, sources: data.sources }
              : m
          )
        )
      }
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === placeholderId
            ? { ...m, loading: false, error: err.message }
            : m
        )
      )
    } finally {
      setLoading(false)
    }
  }

  async function handleSubmit(e) {
    e.preventDefault()
    const question = input.trim()
    if (!question || loading) return
    setInput('')
    setMessages((prev) => [...prev, { id: Date.now(), role: 'user', text: question }])
    await sendQuestion(question)
  }

  // User clicked a clarification option — re-send original question with doc appended
  async function handleClarify(selectedDoc) {
    const refined = `${pendingQuestion} (referring to: ${selectedDoc})`
    setPendingQuestion(null)
    setMessages((prev) => [...prev, { id: Date.now(), role: 'user', text: `Selected: ${selectedDoc}` }])
    await sendQuestion(refined)
  }

  return (
    <div className="chat-container">
      <h2 className="section-title">Ask a Question</h2>

      <div className="chat-history">
        {messages.length === 0 && (
          <p className="chat-empty">
            Upload a document, then ask anything about it.
          </p>
        )}
        {messages.map((msg) => (
          <Message key={msg.id} msg={msg} onClarify={handleClarify} />
        ))}
        <div ref={bottomRef} />
      </div>

      <form className="chat-form" onSubmit={handleSubmit}>
        <input
          className="chat-input"
          type="text"
          placeholder="e.g. What is the liability cap in the CloudBase MSA?"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={loading}
        />
        <button className="chat-send" type="submit" disabled={loading || !input.trim()}>
          {loading ? '…' : 'Ask'}
        </button>
      </form>
    </div>
  )
}
