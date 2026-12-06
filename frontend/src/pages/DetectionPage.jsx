import { useState } from 'react';
import axios from 'axios';

const DetectionPage = () => {
  const [message, setMessage] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  const analyzeMessage = async (e) => {
    e.preventDefault();
    
    if (!message.trim()) {
      setError('Please enter a message to analyze');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const response = await axios.post('/api/v1/predictions/analyze', {
        message: message.trim()
      });

      if (response.data.success) {
        setResult(response.data.data);
      } else {
        setError(response.data.error || 'Analysis failed');
      }
    } catch (err) {
      setError(err.response?.data?.error || 'Failed to analyze message. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const clearResults = () => {
    setMessage('');
    setResult(null);
    setError('');
  };

  return (
    <div className="min-h-screen bg-gray-50 py-12">
      <div className="container mx-auto px-4">
        <div className="max-w-4xl mx-auto">
          {/* Header */}
          <div className="text-center mb-8">
            <h1 className="text-4xl font-bold text-gray-900 mb-4">
              SMS Spam Detection
            </h1>
            <p className="text-xl text-gray-600">
              Enter any SMS message below to check if it's spam
            </p>
          </div>

          {/* Input Form */}
          <div className="card mb-8">
            <form onSubmit={analyzeMessage}>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                SMS Message
              </label>
              <textarea
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                className="textarea"
                rows="6"
                placeholder="Paste your SMS message here... e.g., 'WINNER! You have won $1000! Call now!'"
                disabled={loading}
              />
              
              <div className="flex items-center justify-between mt-4">
                <div className="text-sm text-gray-500">
                  {message.length} / 1000 characters
                </div>
                <div className="flex space-x-3">
                  {result && (
                    <button
                      type="button"
                      onClick={clearResults}
                      className="btn btn-secondary"
                      disabled={loading}
                    >
                      Clear
                    </button>
                  )}
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={loading || !message.trim()}
                  >
                    {loading ? (
                      <span className="flex items-center">
                        <div className="spinner mr-2"></div>
                        Analyzing...
                      </span>
                    ) : (
                      'Analyze Message'
                    )}
                  </button>
                </div>
              </div>
            </form>
          </div>

          {/* Error Message */}
          {error && (
            <div className="bg-danger-50 border border-danger-200 text-danger-700 px-6 py-4 rounded-lg mb-8 animate-fade-in">
              <div className="flex items-center">
                <svg className="w-5 h-5 mr-2" fill="currentColor" viewBox="0 0 20 20">
                  <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                </svg>
                {error}
              </div>
            </div>
          )}

          {/* Results */}
          {result && (
            <div className="animate-fade-in space-y-6">
              {/* Main Result */}
              <div className={`card border-2 ${result.prediction === 'SPAM' ? 'border-danger-300 bg-danger-50' : 'border-success-300 bg-success-50'}`}>
                <div className="flex items-center justify-between mb-4">
                  <h2 className="text-2xl font-bold text-gray-900">
                    Classification Result
                  </h2>
                  <span className={`badge ${result.prediction === 'SPAM' ? 'badge-spam' : 'badge-ham'} text-lg px-4 py-2`}>
                    {result.prediction}
                  </span>
                </div>

                <div className="grid md:grid-cols-2 gap-4">
                  <div>
                    <div className="text-sm text-gray-600 mb-1">Confidence</div>
                    <div className="text-2xl font-bold text-gray-900">
                      {(result.confidence * 100).toFixed(2)}%
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-2 mt-2">
                      <div
                        className={`h-2 rounded-full ${result.prediction === 'SPAM' ? 'bg-danger-600' : 'bg-success-600'}`}
                        style={{ width: `${result.confidence * 100}%` }}
                      ></div>
                    </div>
                  </div>

                  <div>
                    <div className="text-sm text-gray-600 mb-1">Spam Probability</div>
                    <div className="text-2xl font-bold text-danger-600">
                      {(result.spam_probability * 100).toFixed(2)}%
                    </div>
                    <div className="text-sm text-gray-600 mt-1">
                      Ham: {(result.ham_probability * 100).toFixed(2)}%
                    </div>
                  </div>
                </div>
              </div>

              {/* URL Analysis */}
              {result.urls_found && result.urls_found.length > 0 && (
                <div className="card">
                  <h3 className="text-xl font-semibold mb-4 flex items-center">
                    <svg className="w-6 h-6 mr-2 text-yellow-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13.828 10.172a4 4 0 00-5.656 0l-4 4a4 4 0 105.656 5.656l1.102-1.101m-.758-4.899a4 4 0 005.656 0l4-4a4 4 0 00-5.656-5.656l-1.1 1.1" />
                    </svg>
                    URLs Found: {result.urls_found.length}
                  </h3>

                  <div className="space-y-3">
                    {result.urls_found.map((url, index) => (
                      <div key={index} className="bg-gray-50 p-4 rounded-lg">
                        <div className="flex items-start justify-between">
                          <div className="flex-1">
                            <div className="font-mono text-sm text-gray-700 break-all">
                              {url}
                            </div>
                            {result.url_threats && result.url_threats[index] && (
                              <div className="mt-2">
                                {result.url_threats[index].is_phishing ? (
                                  <span className="badge badge-spam">
                                    ⚠️ Known Phishing URL
                                  </span>
                                ) : result.url_threats[index].status === 'checked' ? (
                                  <span className="badge badge-ham">
                                    ✓ Not in phishing database
                                  </span>
                                ) : (
                                  <span className="badge badge-warning">
                                    {result.url_threats[index].status}
                                  </span>
                                )}
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="mt-4 p-4 bg-yellow-50 border border-yellow-200 rounded-lg">
                    <div className="flex items-start">
                      <svg className="w-5 h-5 text-yellow-600 mr-2 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
                        <path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                      </svg>
                      <div className="text-sm text-yellow-800">
                        <strong>Warning:</strong> Never click on suspicious links. Even if not in our database, URLs in spam messages may be malicious.
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Recommendations */}
              <div className="card">
                <h3 className="text-xl font-semibold mb-4">
                  Recommendations
                </h3>
                {result.prediction === 'SPAM' ? (
                  <ul className="space-y-2">
                    <li className="flex items-start">
                      <span className="text-danger-600 mr-2">•</span>
                      <span>Do not respond to this message</span>
                    </li>
                    <li className="flex items-start">
                      <span className="text-danger-600 mr-2">•</span>
                      <span>Do not click any links in the message</span>
                    </li>
                    <li className="flex items-start">
                      <span className="text-danger-600 mr-2">•</span>
                      <span>Delete the message immediately</span>
                    </li>
                    <li className="flex items-start">
                      <span className="text-danger-600 mr-2">•</span>
                      <span>Report to your mobile carrier</span>
                    </li>
                  </ul>
                ) : (
                  <ul className="space-y-2">
                    <li className="flex items-start">
                      <span className="text-success-600 mr-2">•</span>
                      <span>This message appears to be legitimate</span>
                    </li>
                    <li className="flex items-start">
                      <span className="text-success-600 mr-2">•</span>
                      <span>Still exercise caution with any links</span>
                    </li>
                    <li className="flex items-start">
                      <span className="text-success-600 mr-2">•</span>
                      <span>Verify sender identity if unsure</span>
                    </li>
                  </ul>
                )}
              </div>
            </div>
          )}

          {/* Sample Messages */}
          {!result && !loading && (
            <div className="card bg-blue-50 border-blue-200">
              <h3 className="font-semibold text-gray-900 mb-3">
                Try these sample messages:
              </h3>
              <div className="space-y-2">
                <button
                  onClick={() => setMessage("WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To claim call 09061701461.")}
                  className="w-full text-left px-4 py-3 bg-white rounded-lg hover:bg-gray-50 transition-colors text-sm"
                >
                  🎁 Prize/Winner spam
                </button>
                <button
                  onClick={() => setMessage("Hey, are you free for lunch tomorrow? Let me know!")}
                  className="w-full text-left px-4 py-3 bg-white rounded-lg hover:bg-gray-50 transition-colors text-sm"
                >
                  ✅ Legitimate message
                </button>
                <button
                  onClick={() => setMessage("FREE entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121")}
                  className="w-full text-left px-4 py-3 bg-white rounded-lg hover:bg-gray-50 transition-colors text-sm"
                >
                  📱 Competition spam
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default DetectionPage;
