import React from 'react'
import ReactDOM from 'react-dom/client'
import { ClerkProvider } from "@clerk/react"
import App from './App'
import './index.css'

const publishableKey = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY as string | undefined

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    {publishableKey ? (
      <ClerkProvider publishableKey={publishableKey}>
        <App />
      </ClerkProvider>
    ) : (
      <div className="flex min-h-screen items-center justify-center p-8">
        <div className="max-w-md rounded-xl border border-edge bg-panel p-6">
          <h1 className="text-lg font-semibold">Missing VITE_CLERK_PUBLISHABLE_KEY</h1>
          <p className="mt-2 text-sm text-slate-400">
            Copy <code>.env.example</code> to <code>frontend/.env</code> and set your Clerk
            publishable key before starting the frontend.
          </p>
        </div>
      </div>
    )}
  </React.StrictMode>,
)
