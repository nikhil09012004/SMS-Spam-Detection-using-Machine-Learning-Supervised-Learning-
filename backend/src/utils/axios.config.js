import axios from 'axios';

// Configure axios instance for ML service
export const mlServiceClient = axios.create({
  baseURL: process.env.ML_SERVICE_URL || 'http://localhost:5000',
  timeout: 10000,
  headers: {
    'Content-Type': 'application/json'
  }
});

// Add request interceptor
mlServiceClient.interceptors.request.use(
  (config) => {
    console.log(`ML Service Request: ${config.method.toUpperCase()} ${config.url}`);
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

// Add response interceptor
mlServiceClient.interceptors.response.use(
  (response) => {
    return response;
  },
  (error) => {
    if (error.code === 'ECONNREFUSED') {
      console.error('ML Service unavailable - connection refused');
      error.message = 'ML service is not running. Please start Flask service.';
    }
    return Promise.reject(error);
  }
);
