# Run SpamShield and deploy through GitHub to Vercel

This setup uses one GitHub repository and three Vercel projects. MySQL runs on a separate managed database service. The Vercel configuration is prepared locally. A cloud deployment still needs your GitHub repository, Vercel account, and hosted database connection.

## Run on this Windows computer

From the project folder, run `START_ALL_SERVICES.bat`. It opens the ML service, backend, and frontend in three terminals. Open http://localhost:3000 after they start. Close their terminals to stop them.

You can also use three PowerShell terminals.

```powershell
# Terminal 1, starting in the project folder
cd ml-service
py -3 app.py
```

```powershell
# Terminal 2, starting in the project folder
cd backend
npm run dev
```

```powershell
# Terminal 3, starting in the project folder
cd frontend
npm run dev
```

The local ML and API health checks are http://localhost:5000/health and http://localhost:8000/health. The API health endpoint reports process health. Registration is a separate database check.

During setup verification, anonymous prediction worked. MySQL was running, but the credentials in `backend/.env` failed authentication. Set `DATABASE_URL` there to your correct local MySQL connection. Keep the password in that file. If the database is new and empty, run `npx prisma db push` from `backend` to create its tables. Review Prisma's output before making changes to an existing database.

For a fresh computer, install Node.js and Python 3.13, run `npm ci` in both `backend` and `frontend`, run `npm run build` in `backend`, and run `py -3.13 -m pip install -r requirements.txt` from the repository root. Model training dependencies are in `requirements-training.txt`.

## Upload to GitHub

1. Open https://github.com/new and create a repository named `spamshield`. Choose visibility yourself. Create it empty so the first push can use the existing project files.
2. Open PowerShell in this project folder and run the commands below. Replace `YOUR_USERNAME` with your account name.

```powershell
git init -b main
git add .
git status
git commit -m "Prepare SpamShield for Vercel deployment"
git remote add origin https://github.com/YOUR_USERNAME/spamshield.git
git push -u origin main
```

Git may open a browser for authentication. If it requests an author identity, configure `git config user.name` and `git config user.email` with the values you want attached to your commit.

The ignore rules exclude local environment files, dependencies, and build output. They include both npm lockfiles and the two small model files required for prediction. Review the staged files with `git status` before committing.

## Create the online MySQL database

Provision a MySQL database with a provider you choose and obtain its external connection URL. Follow the provider's TLS settings. The URL typically has the form `mysql://USER:PASSWORD@HOST:3306/DATABASE` with any provider-required query parameters. URL-encode special characters in credentials.

Use a new empty database for this deployment. From the `backend` folder, temporarily set `DATABASE_URL` in your terminal to that hosted connection URL, run `npx prisma db push`, then remove the temporary environment variable. This creates the tables from `prisma/schema.prisma`. Put the same URL in the backend project's Vercel environment settings. Your computer's `localhost` database is reachable only locally.

## Import the repository into Vercel three times

Open https://vercel.com/new and import the GitHub repository. Use the following settings for each import. The names are suggestions, and your assigned domains may differ.

| Project | Root directory | Framework | Build |
| --- | --- | --- | --- |
| spamshield-ml | Repository root, `.` | Flask | `python build_ml.py` |
| spamshield-api | `backend` | Express | `npm run build` |
| spamshield-web | `frontend` | Vite | `npm run build`, output `dist` |

### Deploy the ML project first

The root configuration selects Flask, Python 3.13, and `wsgi.py`. The build bundles NLTK data and checks that the saved classifier can make a prediction. `PHISHTANK_API_KEY` is optional for text classification and enables the existing URL lookup integration.

After deployment, open `https://YOUR_ML_DOMAIN/health`. It should return HTTP 200 and `models_loaded: true`. Use its production URL when configuring Express. If deployment protection covers that URL, configure service access before testing API calls.

### Deploy the API project

Set these environment variables in Vercel.

| Variable | Value |
| --- | --- |
| `DATABASE_URL` | Hosted MySQL connection URL |
| `JWT_SECRET` | A generated random secret |
| `JWT_EXPIRES_IN` | `7d` |
| `ML_SERVICE_URL` | `https://YOUR_ML_DOMAIN` |
| `FRONTEND_URL` | Your frontend production origin, updated once assigned |
| `NODE_ENV` | `production` |

You can generate a JWT secret locally with `node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"`. Store the result in Vercel's environment settings.

The build generates Prisma Client. Open `https://YOUR_API_DOMAIN/health` after deployment. Set `ML_SERVICE_URL` to the origin without `/predict`.

### Deploy the frontend project

Set `VITE_API_URL` to `https://YOUR_API_DOMAIN`, without `/api/v1`. Vite embeds this value during the build, so redeploy the frontend whenever it changes.

Once the frontend has its final production domain, set the API project's `FRONTEND_URL` to that exact origin and redeploy the API. Use production domains for this first setup so CORS and deployment protection settings are predictable.

The frontend's `vercel.json` provides routing for direct visits to `/login`, `/register`, and `/detect`.

## Verify the deployed app

Open the frontend's production URL, register a test account, sign in, and analyze a normal message plus an obvious spam sample. Refresh `/detect` to check routing. Confirm the prediction response contains `saved: true` when signed in.

The dashboard and history screens currently show placeholder content. Link-only messages still use the existing fixed HAM fallback. These application issues remain to be fixed before treating the service as a dependable spam or phishing detector.

Frontend build, Prisma generation, and local ML startup are useful checks. The first Vercel build must also verify Linux dependency installation, function bundle size, cloud database connectivity, and service-to-service requests.

## Reference documentation

- Vercel Flask deployment https://vercel.com/docs/frameworks/backend/flask
- Vercel Express deployment https://vercel.com/docs/frameworks/backend/express
- Vercel Python runtime https://vercel.com/docs/functions/runtimes/python
- Vercel rewrites https://vercel.com/docs/routing/rewrites
