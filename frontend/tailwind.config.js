/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: { 900: '#0b0e14', 800: '#11151f', 700: '#1a1f2e', 600: '#252b3d' },
        edge: '#2a3145',
        bull: '#22c55e',
        bear: '#ef4444',
        warn: '#f59e0b',
        accent: '#60a5fa',
      },
      fontFamily: { mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'] },
    },
  },
  plugins: [],
}
