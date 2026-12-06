# SpamShield Backend API

Express.js backend for the SpamShield SMS spam detection platform.

## Tech Stack

- **Runtime**: Node.js 18+
- **Framework**: Express.js
- **Database**: MySQL with Prisma ORM
- **Authentication**: JWT + bcrypt
- **Validation**: Zod
- **Security**: Helmet, CORS, Rate Limiting

## Features

- RESTful API architecture
- JWT authentication
- User registration and login
- SMS spam detection orchestration
- Prediction history management
- Dashboard analytics
- Request validation
- Error handling
- Rate limiting
- Security headers

## Installation

```bash
# Install dependencies
npm install

# Set up environment variables
cp .env.example .env
# Edit .env with your configuration

# Generate Prisma client
npm run prisma:generate

# Run database migrations
npm run prisma:migrate

# Start development server
npm run dev
```

## Database Setup

1. **Create MySQL database:**
```sql
CREATE DATABASE spamshield;
```

2. **Update DATABASE_URL in .env:**
```
DATABASE_URL="mysql://user:password@localhost:3306/spamshield"
```

3. **Run migrations:**
```bash
npm run prisma:migrate
```

4. **View database (optional):**
```bash
npm run prisma:studio
```

## API Endpoints

### Authentication

#### Register User
```http
POST /api/v1/auth/register
Content-Type: application/json

{
  "name": "John Doe",
  "email": "john@example.com",
  "password": "password123"
}
```

#### Login
```http
POST /api/v1/auth/login
Content-Type: application/json

{
  "email": "john@example.com",
  "password": "password123"
}
```

#### Get Current User
```http
GET /api/v1/auth/me
Authorization: Bearer <token>
```

### Predictions

#### Analyze Message
```http
POST /api/v1/predictions/analyze
Content-Type: application/json
Authorization: Bearer <token> (optional)

{
  "message": "WINNER! You have won $1000!",
  "check_urls": true
}
```

#### Get User Predictions
```http
GET /api/v1/predictions?page=1&limit=20&filter=SPAM
Authorization: Bearer <token>
```

#### Get Single Prediction
```http
GET /api/v1/predictions/:id
Authorization: Bearer <token>
```

#### Delete Prediction
```http
DELETE /api/v1/predictions/:id
Authorization: Bearer <token>
```

### Dashboard

#### Get Dashboard Stats
```http
GET /api/v1/dashboard/stats
Authorization: Bearer <token>
```

#### Get Analytics
```http
GET /api/v1/dashboard/analytics?days=7
Authorization: Bearer <token>
```

## Response Format

### Success Response
```json
{
  "success": true,
  "data": {
    // Response data
  }
}
```

### Error Response
```json
{
  "success": false,
  "error": "Error message"
}
```

## Authentication

The API uses JWT (JSON Web Tokens) for authentication.

1. Register or login to get a token
2. Include token in Authorization header:
   ```
   Authorization: Bearer <your_token>
   ```

## Environment Variables

Required variables in `.env`:

```env
NODE_ENV=development
PORT=8000
DATABASE_URL="mysql://user:password@localhost:3306/spamshield"
JWT_SECRET=your_secret_key
JWT_EXPIRES_IN=7d
ML_SERVICE_URL=http://localhost:5000
FRONTEND_URL=http://localhost:3000
RATE_LIMIT_WINDOW_MS=900000
RATE_LIMIT_MAX_REQUESTS=100
```

## Project Structure

```
backend/
├── src/
│   ├── controllers/
│   │   ├── auth.controller.js
│   │   ├── prediction.controller.js
│   │   └── dashboard.controller.js
│   ├── middleware/
│   │   ├── auth.middleware.js
│   │   ├── validation.middleware.js
│   │   └── error.middleware.js
│   ├── routes/
│   │   ├── auth.routes.js
│   │   ├── prediction.routes.js
│   │   └── dashboard.routes.js
│   └── server.js
├── prisma/
│   └── schema.prisma
├── package.json
└── .env.example
```

## Security Features

- **Helmet**: Security headers
- **CORS**: Cross-origin resource sharing
- **Rate Limiting**: Prevent abuse
- **JWT**: Secure authentication
- **bcrypt**: Password hashing
- **Zod**: Input validation
- **Prisma**: SQL injection prevention

## Testing

```bash
# Run tests
npm test

# Run tests in watch mode
npm run test:watch
```

## Deployment

### Using Railway/Render

1. Connect GitHub repository
2. Set environment variables
3. Deploy with:
   - Build command: `npm install && npm run prisma:generate`
   - Start command: `npm start`

### Using Docker

```dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package*.json ./
RUN npm install --production
COPY . .
RUN npx prisma generate
EXPOSE 8000
CMD ["npm", "start"]
```

## Error Handling

The API uses consistent error responses:

- **400**: Bad Request (validation errors)
- **401**: Unauthorized (authentication required)
- **403**: Forbidden (insufficient permissions)
- **404**: Not Found
- **409**: Conflict (duplicate data)
- **500**: Internal Server Error
- **503**: Service Unavailable (ML service down)

## Rate Limiting

Default limits:
- **100 requests** per **15 minutes** per IP
- Configurable via environment variables

## Database Schema

See `prisma/schema.prisma` for complete schema.

**Models:**
- User (id, name, email, passwordHash)
- Prediction (id, userId, messageText, predictedLabel, confidence)
- URLScan (id, predictionId, url, threatStatus, isPhishing)
- Feedback (id, predictionId, userId, suggestedLabel, reviewStatus)

## License

Educational/Portfolio Project
