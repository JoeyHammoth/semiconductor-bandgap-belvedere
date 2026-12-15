// See https://svelte.dev/docs/kit/types#app.d.ts
declare global {
  namespace App {
    // interface Error {}
    // interface Locals {}
    // interface PageData {}
    // interface PageState {}
    // interface Platform {}
  }

  const __COMMIT_HASH__: string;
  const __BUILD_TIME__: string;
  const __BASE_PATH__: string;
}

export {};
