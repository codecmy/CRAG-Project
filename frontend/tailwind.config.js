/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#f7f8fb',
        paper: '#ffffff',
        panel: '#ffffff',
        edge: '#e6e8ee',
        brand: '#0f766e',
        brandSoft: '#ecfdf7',
        text: '#18212b',
        subtle: '#64748b',
      },
      boxShadow: {
        soft: '0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.04)',
      },
    },
  },
  plugins: [],
}
