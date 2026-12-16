import { defineConfig } from '@playwright/test';

const deployedURL = process.env.MINDCARE_BASE_URL;
const localURL = 'http://127.0.0.1:5001';

export default defineConfig({
  testDir: './tests/browser',
  workers: 1,
  timeout: 240_000,
  expect: { timeout: 10_000 },
  use: { baseURL: deployedURL || localURL, trace: 'retain-on-failure' },
  webServer: deployedURL ? undefined : {
    command: process.env.MINDCARE_PYTHON ? `"${process.env.MINDCARE_PYTHON}" server.py` : 'python server.py',
    url: `${localURL}/api/health`,
    timeout: 30_000,
    env: {
      PORT: '5001',
      TF_NUM_INTRAOP_THREADS: '2',
      TF_NUM_INTEROP_THREADS: '1',
    },
  },
});
