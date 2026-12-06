import { useAuth } from '../context/AuthContext';
import { Navigate } from 'react-router-dom';

const HistoryPage = () => {
  const { isAuthenticated } = useAuth();

  if (!isAuthenticated) {
    return <Navigate to="/login" />;
  }

  return (
    <div className="min-h-screen bg-gray-50 py-12">
      <div className="container mx-auto px-4">
        <div className="max-w-6xl mx-auto">
          <h1 className="text-3xl font-bold text-gray-900 mb-8">
            Prediction History
          </h1>

          <div className="card">
            <div className="text-center py-12 text-gray-500">
              <svg className="w-16 h-16 mx-auto mb-4 text-gray-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <p>No prediction history yet</p>
              <a href="/detect" className="text-primary-600 hover:text-primary-700 font-medium mt-2 inline-block">
                Start analyzing messages
              </a>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default HistoryPage;
