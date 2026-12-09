DROP POLICY IF EXISTS "Knowledge base is publicly readable" ON public.knowledge_base;

CREATE POLICY "Authenticated users can read published knowledge"
ON public.knowledge_base
FOR SELECT
TO authenticated
USING (is_draft = false);