import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

const components = {
  // Links from model output open in a new tab and never get the opener.
  a: ({ node: _node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
  // Wide tables scroll inside the bubble instead of stretching the page.
  table: ({ node: _node, ...props }) => (
    <div className="table-wrap">
      <table {...props} />
    </div>
  ),
}

/**
 * Safe Markdown for assistant answers: GitHub-flavored (tables, lists),
 * raw HTML is dropped (`skipHtml`) and URLs go through react-markdown's
 * default sanitizer.
 */
export default function Markdown({ children }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml components={components}>
      {children}
    </ReactMarkdown>
  )
}
