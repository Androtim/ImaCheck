import { initializeApp } from 'firebase/app';
import {
  getAuth,
  GoogleAuthProvider,
  signInWithPopup,
  signOut as firebaseSignOut,
  type User,
} from 'firebase/auth';
import { doc, getDocFromServer, getFirestore } from 'firebase/firestore';
import firebaseConfig from '../firebase-applet-config.json';

const app = initializeApp(firebaseConfig);
export const db = getFirestore(app, firebaseConfig.firestoreDatabaseId);
export const auth = getAuth(app);

export enum OperationType {
  CREATE = 'create',
  UPDATE = 'update',
  DELETE = 'delete',
  LIST = 'list',
  GET = 'get',
  WRITE = 'write',
}

export interface FirestoreErrorInfo {
  error: string;
  operationType: OperationType;
  path: string | null;
  authInfo: {
    userId?: string | null;
    email?: string | null;
    emailVerified?: boolean | null;
    isAnonymous?: boolean | null;
    tenantId?: string | null;
    providerInfo?: { providerId?: string | null; email?: string | null }[];
  };
}

export function handleFirestoreError(
  error: unknown,
  operationType: OperationType,
  path: string | null,
): never {
  const u = auth.currentUser;
  const errInfo: FirestoreErrorInfo = {
    error: error instanceof Error ? error.message : String(error),
    operationType,
    path,
    authInfo: {
      userId: u?.uid,
      email: u?.email,
      emailVerified: u?.emailVerified,
      isAnonymous: u?.isAnonymous,
      tenantId: u?.tenantId,
      providerInfo:
        u?.providerData?.map((p) => ({
          providerId: p.providerId,
          email: p.email,
        })) || [],
    },
  };
  console.error('Firestore Error: ', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

export const POPUP_FALLBACK_CODES = new Set([
  'auth/popup-blocked',
  'auth/popup-closed-by-user',
  'auth/cancelled-popup-request',
  'auth/unauthorized-domain',
]);

export function getStandaloneUrl(): string {
  if (typeof window === 'undefined') return 'http://localhost:5173';
  const url = new URL(window.location.href);
  if (url.hostname === '127.0.0.1') {
    url.hostname = 'localhost';
  }
  return url.toString();
}

export function isEmbeddedWebview(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return window.self !== window.top;
  } catch {
    return true;
  }
}

export function normalizeLocalhostRedirect(): boolean {
  if (typeof window === 'undefined') return false;
  const standaloneUrl = new URL(window.location.href);
  if (standaloneUrl.hostname === '127.0.0.1') {
    standaloneUrl.hostname = 'localhost';
    window.location.replace(standaloneUrl.toString());
    return true;
  }
  return false;
}

export interface GoogleSignInOutcome {
  user: User | null;
  needsBrowserFallback: boolean;
  standaloneUrl: string;
  errorMessage?: string;
}

export async function signInWithGooglePopup(): Promise<GoogleSignInOutcome> {
  const standaloneUrl = getStandaloneUrl();
  if (normalizeLocalhostRedirect()) {
    return { user: null, needsBrowserFallback: false, standaloneUrl };
  }

  const provider = new GoogleAuthProvider();
  provider.setCustomParameters({ prompt: 'select_account' });

  try {
    const cred = await signInWithPopup(auth, provider);
    return {
      user: cred.user,
      needsBrowserFallback: false,
      standaloneUrl,
    };
  } catch (err: unknown) {
    const code =
      typeof err === 'object' && err !== null && 'code' in err
        ? String((err as { code?: unknown }).code)
        : '';
    const message = err instanceof Error ? err.message : 'Sign-in could not be completed.';
    const needsBrowserFallback = isEmbeddedWebview() || POPUP_FALLBACK_CODES.has(code);
    return {
      user: null,
      needsBrowserFallback,
      standaloneUrl,
      errorMessage: needsBrowserFallback
        ? 'Popup sign-in was blocked or is restricted in this preview. Open ImaCheck directly in your browser to sign in with Google.'
        : message,
    };
  }
}

export async function signOutCurrentUser(): Promise<void> {
  await firebaseSignOut(auth);
}

export async function verifyAuthenticatedConnectivity(uid: string): Promise<void> {
  try {
    await getDocFromServer(doc(db, 'userProfiles', uid));
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg.toLowerCase().includes('the client is offline')) {
      console.warn(
        'ImaCheck connectivity notice: client appears offline or cannot reach the remote database.',
      );
    }
  }
}
