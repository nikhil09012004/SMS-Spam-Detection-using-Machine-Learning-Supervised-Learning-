import express from 'express';
import { getDashboardStats, getAnalytics } from '../controllers/dashboard.controller.js';
import { authMiddleware } from '../middleware/auth.middleware.js';

const router = express.Router();

// All dashboard routes are protected
router.get('/stats', authMiddleware, getDashboardStats);
router.get('/analytics', authMiddleware, getAnalytics);

export default router;
