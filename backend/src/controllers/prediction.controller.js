import axios from 'axios';
import { PrismaClient } from '@prisma/client';
import { AppError } from '../middleware/error.middleware.js';

const prisma = new PrismaClient();
const ML_SERVICE_URL = process.env.ML_SERVICE_URL || 'http://localhost:5000';

// Analyze SMS message
export const analyzeMessage = async (req, res, next) => {
  try {
    const { message, check_urls = true } = req.body;
    const userId = req.user?.id; // Optional - may be undefined if not authenticated

    // Call ML service
    const mlResponse = await axios.post(`${ML_SERVICE_URL}/predict`, {
      message,
      check_urls
    }, {
      timeout: 55000 // Allow a cold Python function and up to five URL checks.
    });

    if (!mlResponse.data.success) {
      throw new AppError('ML service failed to analyze message', 503);
    }

    const predictionData = mlResponse.data.data;

    // Save prediction if user is authenticated
    let savedPrediction = null;
    if (userId) {
      savedPrediction = await prisma.prediction.create({
        data: {
          userId,
          messageText: message,
          predictedLabel: predictionData.prediction,
          confidence: predictionData.confidence,
          spamProbability: predictionData.spam_probability,
          hamProbability: predictionData.ham_probability
        }
      });

      // Save URL scans if any
      if (predictionData.url_threats && predictionData.url_threats.length > 0) {
        const urlScans = predictionData.url_threats.map(threat => ({
          predictionId: savedPrediction.id,
          url: threat.url,
          threatStatus: threat.status,
          isPhishing: threat.is_phishing || false
        }));

        await prisma.uRLScan.createMany({
          data: urlScans
        });
      }
    }

    res.json({
      success: true,
      data: {
        ...predictionData,
        predictionId: savedPrediction?.id,
        saved: !!savedPrediction
      }
    });
  } catch (error) {
    if (error.code === 'ECONNREFUSED') {
      return next(new AppError('ML service unavailable. Please ensure Flask service is running.', 503));
    }
    next(error);
  }
};

// Get user's predictions
export const getPredictions = async (req, res, next) => {
  try {
    const userId = req.user.id;
    const { page = 1, limit = 20, filter } = req.query;

    const skip = (parseInt(page) - 1) * parseInt(limit);

    const where = { userId };
    if (filter && (filter === 'SPAM' || filter === 'HAM')) {
      where.predictedLabel = filter;
    }

    const [predictions, total] = await Promise.all([
      prisma.prediction.findMany({
        where,
        skip,
        take: parseInt(limit),
        orderBy: { createdAt: 'desc' },
        include: {
          urlScans: true
        }
      }),
      prisma.prediction.count({ where })
    ]);

    res.json({
      success: true,
      data: {
        predictions,
        pagination: {
          page: parseInt(page),
          limit: parseInt(limit),
          total,
          pages: Math.ceil(total / parseInt(limit))
        }
      }
    });
  } catch (error) {
    next(error);
  }
};

// Get single prediction
export const getPredictionById = async (req, res, next) => {
  try {
    const { id } = req.params;
    const userId = req.user.id;

    const prediction = await prisma.prediction.findFirst({
      where: {
        id: parseInt(id),
        userId
      },
      include: {
        urlScans: true
      }
    });

    if (!prediction) {
      throw new AppError('Prediction not found', 404);
    }

    res.json({
      success: true,
      data: { prediction }
    });
  } catch (error) {
    next(error);
  }
};

// Delete prediction
export const deletePrediction = async (req, res, next) => {
  try {
    const { id } = req.params;
    const userId = req.user.id;

    // Verify ownership
    const prediction = await prisma.prediction.findFirst({
      where: {
        id: parseInt(id),
        userId
      }
    });

    if (!prediction) {
      throw new AppError('Prediction not found', 404);
    }

    // Delete (cascade will handle URL scans)
    await prisma.prediction.delete({
      where: { id: parseInt(id) }
    });

    res.json({
      success: true,
      message: 'Prediction deleted successfully'
    });
  } catch (error) {
    next(error);
  }
};
