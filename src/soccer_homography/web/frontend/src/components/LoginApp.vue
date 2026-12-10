<script setup lang="ts">
  import { onMounted, ref } from "vue";

  const password = ref( "" );
  const error = ref<string | null>( null );
  const submitting = ref( false );
  const submitted = ref( false );

  function readServerError( doc: Document | ParentNode ): string | null {
    const meta = doc.querySelector( 'meta[name="soccer-login-error"]' );
    if ( meta instanceof HTMLMetaElement ) {
      return meta.content || null;
    }
    return null;
  }

  // The server-rendered login page carries any auth failure in this meta tag;
  // surface it on first load without re-submitting the password.
  onMounted( () => {
    const serverError = readServerError( document );
    if ( serverError ) {
      error.value = serverError;
      submitted.value = true;
    }
  } );

  async function submit() {
    if ( !password.value || submitting.value ) return;
    submitting.value = true;
    try {
      // Backend POST reads request.form, so submit natively as a form field.
      const response = await fetch( window.location.href, {
        method: "POST",
        headers: {
          "Content-Type": "application/x-www-form-urlencoded",
          Accept: "application/json",
        },
        body: new URLSearchParams( { password: password.value } ),
        credentials: "same-origin",
      } );
      if ( !response.ok ) {
        // The failed POST re-rendered this page with the server error in a meta
        // tag; pick it up from the response body so there is no full reload.
        const html = await response.text();
        const doc = new DOMParser().parseFromString( html, "text/html" );
        const serverError = readServerError( doc );
        if ( serverError ) {
          error.value = serverError;
          submitted.value = true;
          return;
        }
      }
      // fetch follows redirects, but navigate explicitly in case of proxies.
      window.location.assign( "/" );
    } finally {
      submitting.value = false;
    }
  }

  function onKeydown( event: KeyboardEvent ) {
    if ( event.key === "Enter" ) {
      void submit();
    }
  }
</script>

<template>
  <main class="login-card">
    <h1>Soccer Homography</h1>
    <p v-if=" !submitted ">Sign in to the shared analysis workspace.</p>
    <p class="error" role="alert">{{ error }}</p>
    <form method="post" @submit.prevent=" submit ">
      <label for="password">Workspace password</label>
      <input id="password" name="password" type="password" autocomplete="current-password" required autofocus
        v-model=" password " :disabled=" submitting " @keydown=" onKeydown " />
      <button type="submit" :disabled=" submitting ">Sign in</button>
    </form>
  </main>
</template>