import { useAuth } from '../context/AuthContext';
import { Navigate } from 'react-router-dom';

const DashboardPage = () => {
  const { user, isAuthenticated } = useAuth();

  if (!isAuthenticated) {
    return <Navigate to="/login" />;
  }

  return (
    <div className="min-h-screen bg-gray-50 py-12">
      <div className="container mx-auto px-4">
        <h1 className="text-3xl font-bold text-gray-900 mb-8">
          Welcome, {user?.name || 'User'}!
        </h1>

        <div className="grid md:grid-cols-3 gap-6 mb-8">
          <div className="card bg-gradient-to-br from-primary-500 to-primary-700 text-white">
            <h3 className="text-sm font-medium opacity-90 mb-2">Total Analyzed</h3>
            <p className="text-4xl font-bold">0</p>
          </div>

          <div className="card bg-gradient-to-br from-danger-500 to-danger-700 text-white">
            <h3 className="text-sm font-medium opacity-90 mb-2">Spam Detected</h3>
            <p className="text-4xl font-bold">0</p>
          </div>

          <div className="card bg-gradient-to-br from-success-500 to-success-700 text-white">
            <h3 className="text-sm font-medium opacity-90 mb-2">Legitimate</h3>
            <p className="text-4xl font-bold">0</p>
          </div>
        </div>

        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Recent Activity</h2>
          <div className="text-center py-12 text-gray-500">
            <svg className="w-16 h-16 mx-auto mb-4 text-gray-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
            </svg>
            <p>No messages analyzed yet</p>
            <a href="/detect" className="text-primary-600 hover:text-primary-700 font-medium mt-2 inline-block">
              Analyze your first message
            </a>
          </div>
        </div>
      </div>
    </div>
  );
};

export default DashboardPage;
