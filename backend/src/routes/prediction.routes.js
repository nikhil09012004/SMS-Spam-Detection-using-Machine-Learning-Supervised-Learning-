import express from 'express';
import {
  analyzeMessage,
  getPredictions,
  getPredictionById,
  deletePrediction
} from '../controllers/prediction.controller.js';
import { authMiddleware, optionalAuth } from '../middleware/auth.middleware.js';
import { validate, schemas } from '../middleware/validation.middleware.js';

const router = express.Router();

// Analyze message (public, but saves if authenticated)
router.post('/analyze', optionalAuth, validate(schemas.analyzeSMS), analyzeMessage);

// Protected routes
router.get('/', authMiddleware, getPredictions);
router.get('/:id', authMiddleware, getPredictionById);
router.delete('/:id', authMiddleware, deletePrediction);

export default router;
