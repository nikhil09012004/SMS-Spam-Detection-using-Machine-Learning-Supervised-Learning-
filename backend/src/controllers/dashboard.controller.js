import { PrismaClient } from '@prisma/client';

const prisma = new PrismaClient();

// Get dashboard statistics
export const getDashboardStats = async (req, res, next) => {
  try {
    const userId = req.user.id;

    // Get total predictions
    const totalPredictions = await prisma.prediction.count({
      where: { userId }
    });

    // Get spam count
    const spamCount = await prisma.prediction.count({
      where: {
        userId,
        predictedLabel: 'SPAM'
      }
    });

    // Get ham count
    const hamCount = await prisma.prediction.count({
      where: {
        userId,
        predictedLabel: 'HAM'
      }
    });

    // Get suspicious URLs count
    const suspiciousUrls = await prisma.uRLScan.count({
      where: {
        prediction: { userId },
        isPhishing: true
      }
    });

    // Get recent predictions
    const recentPredictions = await prisma.prediction.findMany({
      where: { userId },
      take: 5,
      orderBy: { createdAt: 'desc' },
      select: {
        id: true,
        messageText: true,
        predictedLabel: true,
        confidence: true,
        createdAt: true
      }
    });

    res.json({
      success: true,
      data: {
        stats: {
          totalPredictions,
          spamCount,
          hamCount,
          suspiciousUrls,
          spamPercentage: totalPredictions > 0 
            ? ((spamCount / totalPredictions) * 100).toFixed(1) 
            : 0
        },
        recentPredictions
      }
    });
  } catch (error) {
    next(error);
  }
};

// Get analytics data
export const getAnalytics = async (req, res, next) => {
  try {
    const userId = req.user.id;
    const { days = 7 } = req.query;

    const daysAgo = new Date();
    daysAgo.setDate(daysAgo.getDate() - parseInt(days));

    // Get predictions grouped by date
    const predictions = await prisma.prediction.findMany({
      where: {
        userId,
        createdAt: {
          gte: daysAgo
        }
      },
      orderBy: { createdAt: 'asc' }
    });

    // Group by date
    const analytics = predictions.reduce((acc, pred) => {
      const date = pred.createdAt.toISOString().split('T')[0];
      
      if (!acc[date]) {
        acc[date] = { spam: 0, ham: 0, total: 0 };
      }
      
      acc[date].total++;
      if (pred.predictedLabel === 'SPAM') {
        acc[date].spam++;
      } else {
        acc[date].ham++;
      }
      
      return acc;
    }, {});

    // Convert to array format
    const chartData = Object.entries(analytics).map(([date, counts]) => ({
      date,
      ...counts
    }));

    res.json({
      success: true,
      data: { analytics: chartData }
    });
  } catch (error) {
    next(error);
  }
};
