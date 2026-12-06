# SpamShield Frontend

React-based frontend for the SpamShield SMS spam detection platform.

## Tech Stack

- **Framework**: React 18
- **Build Tool**: Vite
- **Styling**: Tailwind CSS
- **Routing**: React Router v6
- **HTTP Client**: Axios
- **Charts**: Chart.js + react-chartjs-2

## Features

- Modern, responsive UI
- SMS spam detection interface
- User authentication (login/register)
- User dashboard with analytics
- Prediction history
- Landing page with feature showcase
- Real-time spam analysis results

## Installation

```bash
# Install dependencies
npm install

# Start development server
npm run dev

# Build for production
npm run build

# Preview production build
npm run preview
```

## Development

Server runs on `http://localhost:3000` by default.

API requests are proxied to `http://localhost:8000` (Express backend).

## Project Structure

```
src/
├── components/        # Reusable components
│   ├── Navbar.jsx
│   └── Footer.jsx
├── pages/            # Page components
│   ├── LandingPage.jsx
│   ├── DetectionPage.jsx
│   ├── DashboardPage.jsx
│   ├── HistoryPage.jsx
│   ├── LoginPage.jsx
│   └── RegisterPage.jsx
├── context/          # React context providers
│   └── AuthContext.jsx
├── App.jsx           # Main app component
├── main.jsx          # Entry point
└── index.css         # Global styles
```

## Environment Configuration

The frontend proxies API requests to the backend. Update `vite.config.js` if backend runs on a different port.

## Available Routes

- `/` - Landing page
- `/detect` - SMS detection page
- `/dashboard` - User dashboard (protected)
- `/history` - Prediction history (protected)
- `/login` - Login page
- `/register` - Register page

## Styling

Uses Tailwind CSS with custom configuration:

- Primary color: Blue (customizable in `tailwind.config.js`)
- Danger color: Red (for spam indicators)
- Success color: Green (for ham indicators)

Custom CSS utility classes defined in `index.css`:
- `.btn` - Button styles
- `.card` - Card container
- `.input` - Form inputs
- `.badge` - Status badges

## Authentication

Uses JWT tokens stored in localStorage. Auth state managed via React Context (`AuthContext`).

Protected routes redirect to `/login` if user is not authenticated.

## API Integration

Axios configured to communicate with Express backend at `/api/v1/*`.

Example API call:
```javascript
axios.post('/api/v1/predictions/analyze', { message: text })
```

## Deployment

### Vercel (Recommended)

```bash
npm run build
# Deploy dist/ folder
```

Configure environment variables in Vercel dashboard.

### Netlify

```bash
npm run build
# Deploy dist/ folder with _redirects for SPA routing
```

## License

Educational/Portfolio Project
