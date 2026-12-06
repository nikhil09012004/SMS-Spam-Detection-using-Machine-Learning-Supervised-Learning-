# 🔧 Deployment Troubleshooting Guide

Common issues and their solutions when deploying SpamShield.

---

## 🐛 Git & GitHub Issues

### Issue: "git is not recognized"
**Error:**
```
'git' is not recognized as an internal or external command
```

**Solution:**
1. Install Git: https://git-scm.com/downloads
2. **Close and reopen** Command Prompt
3. Verify: `git --version`

---

### Issue: Authentication failed when pushing to GitHub
**Error:**
```
remote: Support for password authentication was removed
fatal: Authentication failed
```

**Solution:**
Use Personal Access Token instead of password:

1. Go to: https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Select scopes: ✓ **repo** (all)
4. Click "Generate token"
5. **Copy the token** (you won't see it again!)
6. When pushing, use token as password:
   - Username: `your-github-username`
   - Password: `paste-your-token-here`

**Save token for future:**
```bash
git config --global credential.helper store
git push
# Enter username and token once, then it's saved
```

---

### Issue: "Repository not found"
**Error:**
```
remote: Repository not found.
fatal: repository 'https://github.com/...' not found
```

**Solution:**
1. Verify repository exists on GitHub
2. Check repository URL spelling
3. Ensure you have access (if private)
4. Update remote URL:
   ```bash
   git remote set-url origin https://github.com/YOUR_USERNAME/CORRECT_REPO_NAME.git
   ```

---

## ⚛️ Frontend (React/Vite) Issues

### Issue: Build fails - "Cannot find module"
**Error:**
```
Error: Cannot find module 'react'
```

**Solution:**
```bash
cd frontend
rm -rf node_modules package-lock.json
npm install
npm run build
```

---

### Issue: "VITE_API_URL is undefined"
**Symptom:** API calls fail, console shows `undefined/api/...`

**Solution:**
Environment variables in Vite must start with `VITE_`:

1. Create `frontend/.env.production`:
   ```
   VITE_API_URL=https://your-backend.vercel.app/api
   ```

2. In code, access with:
   ```javascript
   import.meta.env.VITE_API_URL
   ```

3. Redeploy:
   ```bash
   vercel --prod
   ```

---

### Issue: CORS error in browser console
**Error:**
```
Access to XMLHttpRequest has been blocked by CORS policy
```

**Solution:**
1. Check backend `CORS_ORIGIN` environment variable matches frontend URL exactly:
   ```
   CORS_ORIGIN=https://your-frontend.vercel.app
   ```
   
2. **No trailing slash!**
   - ✅ Correct: `https://app.vercel.app`
   - ❌ Wrong: `https://app.vercel.app/`

3. Update in Vercel backend → Settings → Environment Variables

4. Redeploy backend: `vercel --prod`

---

### Issue: 404 on page refresh
**Solution:**
Vercel should handle this automatically, but verify `vercel.json` has proper routing.

---

## 🖥️ Backend (Node.js/Express) Issues

### Issue: "Cannot find module '@prisma/client'"
**Error:**
```
Error: Cannot find module '@prisma/client'
```

**Solution:**
```bash
cd backend
npm install
npx prisma generate
vercel --prod
```

---

### Issue: Database connection failed
**Error:**
```
PrismaClientInitializationError: Can't reach database server
```

**Solutions:**

**Check 1: Connection String Format**
PlanetScale requires specific format:
```
mysql://username:password@host/database?sslaccept=strict
```

**Check 2: Copy Full Connection String**
In PlanetScale:
1. Click database
2. Click "Connect"
3. Select "Prisma"
4. Copy the **complete** connection string

**Check 3: SSL Settings**
Add to connection string: `?sslaccept=strict`

**Check 4: Update Environment Variable**
1. Vercel dashboard → Backend project
2. Settings → Environment Variables
3. Update `DATABASE_URL`
4. Redeploy: `vercel --prod`

---

### Issue: JWT_SECRET error
**Error:**
```
Error: JWT_SECRET is not defined
```

**Solution:**
1. Add to Vercel environment variables:
   ```
   JWT_SECRET=your_super_secret_jwt_key_minimum_32_characters_long
   ```

2. Generate secure secret:
   ```bash
   node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
   ```

3. Redeploy: `vercel --prod`

---

### Issue: ML service connection refused
**Error:**
```
Error: ML service unavailable - connection refused
ECONNREFUSED
```

**Solutions:**

**Check 1: ML Service is Running**
Visit ML service health endpoint:
```
https://your-ml-service.onrender.com/health
```

**Check 2: Correct URL**
Verify `ML_SERVICE_URL` in backend environment variables:
- ✅ Correct: `https://spamshield-ml.onrender.com`
- ❌ Wrong: `https://spamshield-ml.onrender.com/` (trailing slash)
- ❌ Wrong: `http://...` (use https)

**Check 3: Render Free Tier Spindown**
First request after 15 min inactivity takes 30-60 seconds.
This is normal. Wait and retry.

---

## 🐍 ML Service (Flask/Python) Issues

### Issue: "Models not found"
**Error:**
```
FileNotFoundError: [Errno 2] No such file or directory: '.../spam_classifier_pipeline.pkl'
```

**Solutions:**

**Option 1: Train on Server (Recommended for Render)**
Build command:
```
pip install -r requirements.txt && cd .. && python train_model.py && cd ml-service
```

This trains models during deployment.

**Option 2: Upload Models Manually**
If models are large:
1. Use Render persistent disk
2. Or use cloud storage (S3, Google Cloud Storage)
3. Update model loading path in `app.py`

**Option 3: Include in Git (if small)**
Temporarily remove `*.pkl` from `.gitignore`, commit, push, then add back.

---

### Issue: NLTK data not found
**Error:**
```
LookupError: Resource punkt not found
```

**Solution:**
Add to `requirements.txt`:
```
nltk==3.8.1
```

Add to `ml-service/app.py` startup:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')
```

Or add to build command:
```bash
pip install -r requirements.txt && python -m nltk.downloader punkt stopwords punkt_tab
```

---

### Issue: Render deployment stuck on "Building..."
**Solution:**
1. Check Render logs for errors
2. Verify `requirements.txt` has correct package versions
3. Training models takes 5-10 minutes (normal)
4. If stuck >15 minutes, cancel and redeploy

---

### Issue: 502 Bad Gateway on ML service
**Causes:**
1. **Service is spinning down** (Render free tier)
   - Wait 30-60 seconds and retry
   - This is expected behavior

2. **Application crashed**
   - Check Render logs
   - Look for Python errors

3. **Port binding issue**
   - Ensure `app.run(port=os.getenv('PORT', 5000))`
   - Render provides PORT environment variable

---

## 🗄️ Database (PlanetScale) Issues

### Issue: "Database does not exist"
**Solution:**
```bash
cd backend
npx prisma db push
```

This creates tables based on your schema.

---

### Issue: Prisma migration errors
**Error:**
```
Error: P3009: Migrations failed
```

**Solution:**
For PlanetScale (serverless):
```bash
# Don't use migrate, use db push instead
npx prisma db push
```

---

### Issue: Connection pool timeout
**Solution:**
PlanetScale has connection limits. Add to DATABASE_URL:
```
?connection_limit=5&pool_timeout=10
```

---

## 🚀 Vercel Deployment Issues

### Issue: Build exceeds time limit
**Error:**
```
Error: Command timed out after 15 minutes
```

**Solution:**
1. Simplify build command
2. Move heavy operations to post-deploy
3. Or upgrade Vercel plan (if needed)

---

### Issue: "Module not found" in production but works locally
**Solution:**
1. Check case sensitivity (Linux is case-sensitive)
   - ❌ Wrong: `import Component from './component'` (wrong case)
   - ✅ Correct: `import Component from './Component'`

2. Verify all imports use correct relative paths

3. Check `package.json` has all dependencies (not just devDependencies)

---

### Issue: Environment variables not working
**Solution:**
1. Variables must be added in **Vercel Dashboard**, not `.env` files
2. Redeploy after adding variables
3. Verify variable names (case-sensitive)
4. For Vite: must start with `VITE_`

---

## 🔐 Authentication Issues

### Issue: "Invalid token" errors
**Solutions:**
1. Ensure same `JWT_SECRET` everywhere
2. Check token expiration (`JWT_EXPIRES_IN`)
3. Clear browser localStorage and re-login
4. Verify token format in Authorization header:
   ```
   Authorization: Bearer <token>
   ```

---

### Issue: Password hash failing
**Solution:**
Ensure `bcryptjs` is installed (not `bcrypt`):
```json
"dependencies": {
  "bcryptjs": "^2.4.3"
}
```

---

## 🌐 General Networking Issues

### Issue: Request timeout
**Solutions:**
1. Increase timeout in axios config:
   ```javascript
   timeout: 30000 // 30 seconds
   ```

2. Check if target service is up

3. Verify firewall/network settings

---

### Issue: SSL certificate errors
**Solution:**
All deployed services should use HTTPS:
- Vercel: Automatic HTTPS ✓
- Render: Automatic HTTPS ✓
- PlanetScale: Requires SSL ✓

Ensure all URLs use `https://` not `http://`

---

## 🔍 Debugging Tips

### Check Vercel Logs
```bash
vercel logs <deployment-url>
```

Or in Vercel Dashboard → Project → Deployments → View Logs

### Check Render Logs
Render Dashboard → Service → Logs tab

Real-time logs shown during deployment and runtime

### Test API Endpoints Directly

**Test ML Service:**
```bash
curl -X POST https://your-ml-service.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"WINNER! You won cash!\"}"
```

**Test Backend:**
```bash
curl https://your-backend.vercel.app/api/health
```

### Browser Console
F12 → Console tab
- Check for errors
- Verify API URLs
- Check network tab for failed requests

---

## 📞 Still Stuck?

1. **Read the logs** - Most issues are explained there
2. **Google the exact error** - Usually someone solved it
3. **Check service status pages:**
   - Vercel: https://www.vercel-status.com/
   - Render: https://status.render.com/
   - PlanetScale: https://status.planetscale.com/

4. **Review documentation:**
   - Your `GITHUB_VERCEL.md`
   - Service-specific docs

5. **Start over with one service** - Deploy one at a time
   - First: ML Service
   - Second: Backend
   - Third: Frontend

---

## ✅ Quick Health Check

Run these to verify all services:

```bash
# ML Service
curl https://your-ml-service.onrender.com/health

# Backend
curl https://your-backend.vercel.app/api/health

# Frontend
curl https://your-frontend.vercel.app
```

All should return 200 OK.

---

**Last Updated:** November 2026
