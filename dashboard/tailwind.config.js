/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        river: {
          DEFAULT: '#0F3D5C',
          dark: '#0A2C43',
          light: '#1E5A82',
        },
        page: '#F5F2EA',
        card: '#FFFFFF',
        risk: {
          normal: '#3F7D4F',
          normalBg: '#E7F1E9',
          alert: '#C7871D',
          alertBg: '#FBF0DC',
          critical: '#B3402E',
          criticalBg: '#F9E5E1',
        },
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', 'sans-serif'],
        mono: ['"IBM Plex Mono"', 'monospace'],
      },
    },
  },
  plugins: [],
}
